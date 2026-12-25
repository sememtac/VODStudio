//! OpenAI-compatible chat completions: OpenAI itself, LM Studio, llama.cpp server, vLLM, Gemini's
//! compatibility endpoint and most hosted models. Structured output through `response_format: json_schema`, or,
//! from a server that turns that down (DeepSeek, Zhipu), `json_object` with the schema in the prompt. The base URL
//! includes the version prefix (`https://api.openai.com/v1`, `http://127.0.0.1:1234/v1`). Pictures go as `image_url`
//! parts (data URLs) before the user's text. No such server says whether a model reads them: the model is asked
//! ([`super::test_sight`]). A model that thinks before it answers is found out by a reply (its thinking returned or
//! counted, or the reply cut off with nothing written) and given room from then on ([`THINKING_ROOM`]).

use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};

use super::picture::data_url;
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
    /// The server turned `json_schema` down: it's asked for a JSON object, the schema in the prompt.
    json_object: AtomicBool,
    /// Models a reply showed to think before they answer: they get room to ([`THINKING_ROOM`]).
    thinkers: Mutex<HashSet<String>>,
}

/// Room for a model's thinking as well as its answer. Where a model thinks first, its thinking counts toward the
/// cap, and a cap sized for the answer alone cuts the reply off before the answer is whole, or before it begins. No
/// server of this kind says which models think, and no one setting turns thinking off on all of them, so the room
/// is given once a reply shows the model thought. Only what is generated is billed.
const THINKING_ROOM: u32 = 16_000;

impl OpenAiCompatible {
    pub fn new(config: ProviderConfig, api_key: Option<String>) -> Result<Self> {
        let local = is_loopback(&config.base_url);
        let (json_object, thinkers) = (AtomicBool::new(false), Mutex::default());
        Ok(Self { config, http: http_client()?, api_key, local, json_object, thinkers })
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
    if is_openai(base_url) { "max_completion_tokens" } else { "max_tokens" }
}

fn is_openai(base_url: &str) -> bool {
    reqwest::Url::parse(base_url).ok().is_some_and(|u| u.host_str() == Some("api.openai.com"))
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
    /// The model's thinking, where a server returns it, under either name servers use (some send both).
    #[serde(default)]
    reasoning: Option<Value>,
    #[serde(default)]
    reasoning_content: Option<Value>,
}

impl Message {
    /// Whether the reply came with any thinking.
    fn thought(&self) -> bool {
        [&self.reasoning, &self.reasoning_content].into_iter().flatten().any(|thinking| match thinking {
            Value::Null => false,
            Value::String(text) => !text.is_empty(),
            _ => true,
        })
    }
}

#[derive(Debug, Deserialize)]
struct Usage {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    #[serde(default)]
    completion_tokens_details: Option<UsageDetails>,
}

#[derive(Debug, Deserialize)]
struct UsageDetails {
    /// Tokens of thinking among those generated, where a server counts them.
    #[serde(default)]
    reasoning_tokens: Option<u32>,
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
        if self.json_object.load(Ordering::Relaxed) {
            return self.ask(req, true).await;
        }
        match self.ask(req, false).await {
            // Turned down (400 or 422): servers that copy the API often take only `json_object` (DeepSeek: "This
            // response_format type is unavailable now"). Asked again that way, and from then on if it answers.
            Err(Error::Provider { message, .. }) if message.starts_with("400") || message.starts_with("422") => {
                let answer = self.ask(req, true).await;
                if answer.is_ok() {
                    self.json_object.store(true, Ordering::Relaxed);
                }
                answer
            }
            other => other,
        }
    }
}

impl OpenAiCompatible {
    /// One request: the reply held to the schema (`json_schema`), or asked for as a JSON object, the schema in the
    /// system prompt (`json_object`; the engine checks the reply either way).
    async fn ask(&self, req: &JsonRequest, json_object: bool) -> Result<JsonResponse> {
        let (system, format) = if json_object {
            let system = format!(
                "{}\n\nReply with one JSON object, valid against this JSON Schema:\n{}",
                req.system, req.schema
            );
            (system, json!({ "type": "json_object" }))
        } else {
            let format = json!({ "type": "json_schema", "json_schema": { "name": "reply", "strict": true, "schema": req.schema } });
            (req.system.clone(), format)
        };
        // Pictures first, in order, then the text that asks about them.
        let user = if req.images.is_empty() {
            json!(req.user)
        } else {
            let picture = |p: &Vec<u8>| json!({ "type": "image_url", "image_url": { "url": data_url(p) } });
            let text = json!({ "type": "text", "text": req.user });
            Value::Array(req.images.iter().map(picture).chain([text]).collect())
        };
        let mut body = json!({
            "model": req.model,
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": user },
            ],
            "temperature": req.temperature,
            "response_format": format,
        });
        // A server that copies the API applies its model's own penalties unless told otherwise (OpenAI's API has
        // none by default, and its reasoning models refuse the fields).
        if !is_openai(&self.config.base_url) {
            body["presence_penalty"] = json!(0);
            body["frequency_penalty"] = json!(0);
        }
        let mut roomy = self.thinkers.lock().unwrap().contains(&req.model);
        // What the answer took in all, a reply cut off on the way included.
        let (mut input_tokens, mut output_tokens, mut resent) = (None, None, 0);
        loop {
            let cap = if roomy { req.max_output_tokens.max(THINKING_ROOM) } else { req.max_output_tokens };
            body[max_tokens_field(&self.config.base_url)] = json!(cap);
            let post = self.request(reqwest::Method::POST, "/chat/completions").json(&body);
            let (text, retries) = send(&self.config.name, self.local, post).await?;
            resent += retries;
            let completion: Completion = serde_json::from_str(&text).map_err(|e| self.error(e.to_string()))?;
            let (mut counted_thinking, mut written) = (false, None);
            if let Some(usage) = &completion.usage {
                let add = |total: Option<u32>, n: Option<u32>| n.map(|n| total.unwrap_or(0) + n).or(total);
                input_tokens = add(input_tokens, usage.prompt_tokens);
                output_tokens = add(output_tokens, usage.completion_tokens);
                let details = usage.completion_tokens_details.as_ref();
                counted_thinking = details.and_then(|d| d.reasoning_tokens).is_some_and(|n| n > 0);
                written = usage.completion_tokens;
            }
            let choice =
                completion.choices.into_iter().next().ok_or_else(|| self.error("reply without choices".into()))?;
            if let Some(refusal) = choice.message.refusal {
                return Err(self.error(format!("the model refused: {refusal}")));
            }
            let cut_off = choice.finish_reason.as_deref() == Some("length");
            // The model thought before it answered: its thinking came back, or was counted, or the reply was cut
            // off with nothing written (not even white space: the tokens went somewhere). It has room from now on.
            let thought = counted_thinking
                || choice.message.thought()
                || (cut_off && choice.message.content.as_deref().is_none_or(str::is_empty));
            if thought && !roomy {
                self.thinkers.lock().unwrap().insert(req.model.clone());
            }
            if cut_off {
                // Thinking took the answer's room: asked again with room for both.
                if thought && !roomy {
                    roomy = true;
                    continue;
                }
                let why = match written {
                    // Stopped well short of its cap: it was the server that ran out of room, in the context it
                    // gives the model (the prompt, pictures and thinking included).
                    Some(n) if u64::from(n) * 10 < u64::from(cap) * 9 => format!(
                        "reply cut off after {n} tokens, short of the {cap} it may take: the model's context is \
                         full (its server sets the size)"
                    ),
                    _ => format!("reply cut off at {cap} tokens"),
                };
                return Err(invalid_reply(&self.config.name, why));
            }
            let value = parse_reply(&self.config.name, choice.message.content.as_deref().unwrap_or_default())?;
            return Ok(JsonResponse { value, input_tokens, output_tokens, retries: resent, tokens: vec![] });
        }
    }
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;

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
            probabilities: false,
            images: vec![],
        }
    }

    fn completion(content: &str, finish: &str) -> Value {
        json!({"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
               "usage": {"prompt_tokens": 812, "completion_tokens": 9}})
    }

    /// A completion whose content is `{"score": 4}`.
    fn scored() -> (StatusCode, Value) {
        (StatusCode::OK, json!({"choices": [{"message": {"content": "{\"score\": 4}"}, "finish_reason": "stop"}]}))
    }

    #[tokio::test]
    async fn asks_for_a_json_object_where_json_schema_is_turned_down() {
        // As DeepSeek answers `json_schema`.
        let reply: Reply = Box::new(|_, body| match body["response_format"]["type"].as_str() {
            Some("json_schema") => {
                (StatusCode::BAD_REQUEST, json!({"error": {"message": "This response_format type is unavailable now"}}))
            }
            _ => scored(),
        });
        let (p, log) = provider(reply, Some("sk-test")).await;
        assert_eq!(p.complete_json(&request()).await.unwrap().value, json!({"score": 4}));
        p.complete_json(&request()).await.unwrap();
        let bodies = log.bodies("/v1/chat/completions");
        let formats: Vec<&str> = bodies.iter().map(|b| b["response_format"]["type"].as_str().unwrap()).collect();
        // Turned down once, then asked for a JSON object from the start.
        assert_eq!(formats, ["json_schema", "json_object", "json_object"]);
        let system = bodies[1]["messages"][0]["content"].as_str().unwrap();
        assert!(
            system.starts_with("rubric") && system.contains("JSON Schema") && system.contains("\"score\""),
            "{system}"
        );
        assert!(log.headers("/v1/chat/completions").iter().all(|h| h["authorization"] == "Bearer sk-test"));
    }

    #[tokio::test]
    async fn a_request_wrong_both_ways_keeps_asking_with_the_schema() {
        let reply: Reply = Box::new(|_, _| (StatusCode::BAD_REQUEST, json!({"error": {"message": "Model Not Exist"}})));
        let (p, log) = provider(reply, None).await;
        assert!(p.complete_json(&request()).await.unwrap_err().to_string().contains("Model Not Exist"));
        p.complete_json(&request()).await.unwrap_err();
        let bodies = log.bodies("/v1/chat/completions");
        let formats: Vec<&str> = bodies.iter().map(|b| b["response_format"]["type"].as_str().unwrap()).collect();
        assert_eq!(formats, ["json_schema", "json_object", "json_schema", "json_object"]);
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
        assert_eq!((body["presence_penalty"].clone(), body["frequency_penalty"].clone()), (json!(0), json!(0)));
        assert_eq!(log.headers("/v1/chat/completions")[0]["authorization"], "Bearer sk-test");
    }

    #[tokio::test]
    async fn pictures_go_as_data_urls_before_the_text() {
        let (p, log) = provider(Box::new(|_, _| scored()), None).await;
        let frame = vec![0xFF, 0xD8, 0xFF];
        let shown = JsonRequest { images: vec![frame, crate::llm::picture::flat([0, 153, 68])], ..request() };
        p.complete_json(&shown).await.unwrap();
        let content = &log.bodies("/v1/chat/completions")[0]["messages"][1]["content"];
        assert_eq!(content[0], json!({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/"}}));
        assert!(content[1]["image_url"]["url"].as_str().unwrap().starts_with("data:image/png;base64,iVBORw0KGgo"));
        assert_eq!(content[2], json!({"type": "text", "text": "window"}));
        // Text alone goes as it did, and no server of this kind says whether a model reads pictures.
        p.complete_json(&request()).await.unwrap();
        assert_eq!(log.bodies("/v1/chat/completions")[1]["messages"][1]["content"], json!("window"));
        assert_eq!(p.sees("some-model").await.unwrap(), None);
    }

    #[tokio::test]
    async fn no_auth_header_without_a_key() {
        let (p, log) = provider(Box::new(|_, _| (StatusCode::OK, completion("{\"score\": 1}", "stop"))), None).await;
        p.complete_json(&request()).await.unwrap();
        assert!(log.headers("/v1/chat/completions")[0].get("authorization").is_none());
    }

    #[tokio::test]
    async fn cut_off_and_refused_replies() {
        // Cut off at its cap of 300 tokens; then after 9 of them: it was the server's context that was full.
        let at_cap = json!({"choices": [{"message": {"content": "{\"sco"}, "finish_reason": "length"}],
                            "usage": {"prompt_tokens": 812, "completion_tokens": 300}});
        let (p, _) = provider(Box::new(move |_, _| (StatusCode::OK, at_cap.clone())), None).await;
        let err = p.complete_json(&request()).await.unwrap_err();
        assert!(
            matches!(err, Error::InvalidReply { .. }) && err.to_string().contains("cut off at 300 tokens"),
            "{err}"
        );
        let (p, _) = provider(Box::new(|_, _| (StatusCode::OK, completion("{\"sco", "length"))), None).await;
        let err = p.complete_json(&request()).await.unwrap_err();
        assert!(matches!(err, Error::InvalidReply { .. }), "{err}");
        assert!(err.to_string().contains("after 9 tokens, short of the 300 it may take: the model's context is full"));
        let refusal = json!({"choices": [{"message": {"content": null, "refusal": "no"}, "finish_reason": "stop"}]});
        let (p, _) = provider(Box::new(move |_, _| (StatusCode::OK, refusal.clone())), None).await;
        assert!(p.complete_json(&request()).await.unwrap_err().to_string().contains("refused"));
    }

    #[tokio::test]
    async fn a_model_that_thinks_first_is_given_room_once_a_reply_shows_it() {
        // As servers answer for a model whose cap went to its thinking: cut off with nothing written, or with the
        // answer begun and the thinking beside it. Another counts its thinking in a reply that came whole.
        let reply: Reply = Box::new(|_, body| {
            let cut = |written: &str| {
                json!({"choices": [{"message": {"content": written, "reasoning": "Let me think."},
                                    "finish_reason": "length"}],
                       "usage": {"prompt_tokens": 800, "completion_tokens": 300}})
            };
            let tight = body["max_tokens"].as_u64().unwrap() < 1000;
            let said = match body["model"].as_str() {
                Some("thinker") if tight => cut(""),
                Some("half-done") if tight => cut("{\"sco"),
                Some("counted") => {
                    let mut whole = completion("{\"score\": 4}", "stop");
                    whole["usage"]["completion_tokens_details"] = json!({"reasoning_tokens": 200});
                    whole
                }
                _ => completion("{\"score\": 4}", "stop"),
            };
            (StatusCode::OK, said)
        });
        let (p, log) = provider(reply, None).await;
        let asked = |model: &str| JsonRequest { model: model.into(), ..request() };
        let resp = p.complete_json(&asked("thinker")).await.unwrap();
        // The reply that was cut off was paid for too.
        assert_eq!((resp.value, resp.input_tokens, resp.output_tokens), (json!({"score": 4}), Some(1612), Some(309)));
        // From then on the model has room from the start. Another model of the server keeps its own cap until a
        // reply of its own shows that it thinks.
        p.complete_json(&asked("thinker")).await.unwrap();
        p.complete_json(&request()).await.unwrap();
        p.complete_json(&asked("half-done")).await.unwrap();
        p.complete_json(&asked("counted")).await.unwrap();
        p.complete_json(&asked("counted")).await.unwrap();
        let caps: Vec<_> = log.bodies("/v1/chat/completions").iter().map(|b| b["max_tokens"].clone()).collect();
        let (tight, room) = (json!(300), json!(THINKING_ROOM));
        let expected = [&tight, &room, &room, &tight, &tight, &room, &tight, &room];
        assert_eq!(caps.iter().collect::<Vec<_>>(), expected);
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
        assert!(is_openai("https://api.openai.com/v1") && !is_openai("https://api.example.org/v1"));
    }
}
