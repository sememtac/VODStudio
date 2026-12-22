//! OpenAI-compatible chat completions: OpenAI itself, LM Studio, llama.cpp server, vLLM, Gemini's
//! compatibility endpoint and most hosted models. Structured output through `response_format: json_schema`.
//! The base URL includes the version prefix (`https://api.openai.com/v1`, `http://127.0.0.1:1234/v1`).

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use super::{
    JsonRequest, JsonResponse, LlmProvider, ModelInfo, ProviderConfig, check, http_client, invalid_reply, is_loopback,
    parse_reply, send,
};
use crate::{Error, Result};

pub struct OpenAiCompatible {
    config: ProviderConfig,
    http: reqwest::Client,
    api_key: Option<String>,
    local: bool,
}

impl OpenAiCompatible {
    pub fn new(config: ProviderConfig, api_key: Option<String>) -> Result<Self> {
        let local = is_loopback(&config.base_url);
        Ok(Self { config, http: http_client()?, api_key, local })
    }

    fn request(&self, method: reqwest::Method, path: &str) -> reqwest::RequestBuilder {
        let url = format!("{}{path}", self.config.base_url.trim_end_matches('/'));
        let req = self.http.request(method, url);
        match &self.api_key {
            Some(key) => req.bearer_auth(key),
            None => req,
        }
    }

    fn error(&self, message: String) -> Error {
        Error::Provider { provider: self.config.name.clone(), message }
    }
}

/// OpenAI's own API wants `max_completion_tokens` (its reasoning models reject `max_tokens`); the servers that
/// copy the API mostly know only `max_tokens`.
fn max_tokens_field(base_url: &str) -> &'static str {
    let openai = reqwest::Url::parse(base_url).ok().is_some_and(|u| u.host_str() == Some("api.openai.com"));
    if openai { "max_completion_tokens" } else { "max_tokens" }
}

#[derive(Debug, Deserialize)]
struct Completion {
    #[serde(default)]
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
struct Choice {
    message: Message,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Message {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    refusal: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Usage {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
}

#[async_trait]
impl LlmProvider for OpenAiCompatible {
    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    fn concurrency(&self) -> usize {
        if self.local { 1 } else { 4 }
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        #[derive(Deserialize)]
        struct Models {
            #[serde(default)]
            data: Vec<Model>,
        }
        #[derive(Deserialize)]
        struct Model {
            id: String,
        }
        let resp = self.request(reqwest::Method::GET, "/models").send().await;
        let models: Models =
            check(&self.config.name, resp).await?.json().await.map_err(|e| self.error(e.to_string()))?;
        Ok(models
            .data
            .into_iter()
            .map(|m| ModelInfo {
                id: m.id,
                size_bytes: None,
                context_tokens: None,
                local: self.local,
                parameters: None,
                quantization: None,
            })
            .collect())
    }

    async fn complete_json(&self, req: &JsonRequest) -> Result<JsonResponse> {
        let mut body = json!({
            "model": req.model,
            "messages": [
                { "role": "system", "content": req.system },
                { "role": "user", "content": req.user },
            ],
            "temperature": req.temperature,
            "response_format": {
                "type": "json_schema",
                "json_schema": { "name": "reply", "strict": true, "schema": req.schema },
            },
        });
        body[max_tokens_field(&self.config.base_url)] = json!(req.max_output_tokens);
        let post = self.request(reqwest::Method::POST, "/chat/completions").json(&body);
        let (text, retries) = send(&self.config.name, self.local, post).await?;
        let completion: Completion = serde_json::from_str(&text).map_err(|e| self.error(e.to_string()))?;
        let choice = completion.choices.into_iter().next().ok_or_else(|| self.error("reply without choices".into()))?;
        if let Some(refusal) = choice.message.refusal {
            return Err(self.error(format!("the model refused: {refusal}")));
        }
        if choice.finish_reason.as_deref() == Some("length") {
            return Err(invalid_reply(&self.config.name, format!("reply cut off at {} tokens", req.max_output_tokens)));
        }
        let value = parse_reply(&self.config.name, choice.message.content.as_deref().unwrap_or_default())?;
        let usage = completion.usage;
        Ok(JsonResponse {
            value,
            input_tokens: usage.as_ref().and_then(|u| u.prompt_tokens),
            output_tokens: usage.as_ref().and_then(|u| u.completion_tokens),
            retries,
        })
    }
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use serde_json::{Value, json};

    use super::*;
    use crate::llm::ProviderKind;
    use crate::llm::mock::{self, Reply};

    async fn provider(reply: Reply, key: Option<&str>) -> (OpenAiCompatible, mock::Recorded) {
        let (base, log) = mock::serve(reply).await;
        let cfg = ProviderConfig {
            name: "LM Studio (local)".into(),
            kind: ProviderKind::OpenAiCompatible,
            base_url: format!("{base}/v1"),
            keychain_entry: None,
        };
        (OpenAiCompatible::new(cfg, key.map(str::to_string)).unwrap(), log)
    }

    fn request() -> JsonRequest {
        JsonRequest {
            model: "some-model".into(),
            system: "rubric".into(),
            user: "window".into(),
            schema: json!({"type": "object", "properties": {"score": {"type": "integer"}}, "required": ["score"],
                           "additionalProperties": false}),
            temperature: 0.2,
            max_output_tokens: 300,
            context_tokens: Some(4096),
        }
    }

    fn completion(content: &str, finish: &str) -> Value {
        json!({"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
               "usage": {"prompt_tokens": 812, "completion_tokens": 9}})
    }

    #[tokio::test]
    async fn sends_a_json_schema_response_format() {
        let (p, log) =
            provider(Box::new(|_, _| (StatusCode::OK, completion("{\"score\": 4}", "stop"))), Some("sk-test")).await;
        let resp = p.complete_json(&request()).await.unwrap();
        assert_eq!(resp.value, json!({"score": 4}));
        assert_eq!((resp.input_tokens, resp.output_tokens), (Some(812), Some(9)));
        let body = &log.bodies("/v1/chat/completions")[0];
        assert_eq!(body["response_format"]["type"], "json_schema");
        assert_eq!(body["response_format"]["json_schema"]["schema"], request().schema);
        assert_eq!((body["max_tokens"].clone(), body["model"].clone()), (json!(300), json!("some-model")));
        assert_eq!(log.headers("/v1/chat/completions")[0]["authorization"], "Bearer sk-test");
    }

    #[tokio::test]
    async fn no_auth_header_without_a_key() {
        let (p, log) = provider(Box::new(|_, _| (StatusCode::OK, completion("{\"score\": 1}", "stop"))), None).await;
        p.complete_json(&request()).await.unwrap();
        assert!(log.headers("/v1/chat/completions")[0].get("authorization").is_none());
    }

    #[tokio::test]
    async fn cut_off_and_refused_replies() {
        let (p, _) = provider(Box::new(|_, _| (StatusCode::OK, completion("{\"sco", "length"))), None).await;
        assert!(matches!(p.complete_json(&request()).await, Err(Error::InvalidReply { .. })));
        let refusal = json!({"choices": [{"message": {"content": null, "refusal": "no"}, "finish_reason": "stop"}]});
        let (p, _) = provider(Box::new(move |_, _| (StatusCode::OK, refusal.clone())), None).await;
        assert!(p.complete_json(&request()).await.unwrap_err().to_string().contains("refused"));
    }

    #[tokio::test]
    async fn lists_models() {
        let (p, _) = provider(
            Box::new(|_, _| (StatusCode::OK, json!({"object": "list", "data": [{"id": "a"}, {"id": "b"}]}))),
            None,
        )
        .await;
        let ids: Vec<_> = p.list_models().await.unwrap().into_iter().map(|m| (m.id, m.local)).collect();
        assert_eq!(ids, [("a".to_string(), true), ("b".to_string(), true)]);
    }

    #[test]
    fn hosts() {
        assert!(is_loopback("http://127.0.0.1:1234/v1") && is_loopback("http://localhost:8080/v1"));
        assert!(is_loopback("http://[::1]:8080/v1") && !is_loopback("https://api.openai.com/v1"));
        assert_eq!(max_tokens_field("https://api.openai.com/v1"), "max_completion_tokens");
        assert_eq!(max_tokens_field("http://127.0.0.1:1234/v1"), "max_tokens");
    }
}
