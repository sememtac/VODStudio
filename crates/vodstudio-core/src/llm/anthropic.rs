//! Anthropic's Messages API (Claude), over plain HTTP (there is no official Rust SDK). Structured output through
//! `output_config.format`; the system prompt marked for caching (it's the same for every window of a run, so after
//! the first window it's read from the cache at a tenth of the price); the key sent as `x-api-key`. API version
//! 2026-10-21, which takes no sampling settings: a profile's temperature doesn't apply to Claude. Pictures go as
//! `image` blocks before the user's text; the Models API says whether a model reads them.

use std::collections::HashMap;
use std::sync::Mutex;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::picture::{base64, media_type};
use super::{
    JsonRequest, JsonResponse, LlmProvider, ModelInfo, ProviderConfig, check, http_client, invalid_reply, parse_reply,
    send,
};
use crate::{Error, Result};

const API_VERSION: &str = "2026-10-21";
/// Room for the model's thinking as well as its answer: on current models thinking is always on and counts toward
/// `max_tokens`, so a cap sized for the answer alone would cut it off. Only what's generated is billed.
const MIN_MAX_TOKENS: u32 = 16_000;
/// Schema keywords the API rejects. The engine checks replies against what they said itself.
const UNSUPPORTED: &[&str] = &[
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "uniqueItems",
];

pub struct Anthropic {
    config: ProviderConfig,
    http: reqwest::Client,
    key: String,
    /// What each model can do, as a listing or an earlier answer said: asked of the API once.
    described: Mutex<HashMap<String, Vec<String>>>,
}

/// What a model's description says it can do, in the words the other runtimes use: its image input as `vision`,
/// its thinking as `thinking`. None: it says nothing of either (not a description of a model).
fn capabilities(described: &Value) -> Option<Vec<String>> {
    let said = |pointer: &str| described.pointer(pointer).and_then(Value::as_bool);
    let (vision, thinking) = (said("/capabilities/image_input/supported"), said("/capabilities/thinking/supported"));
    if vision.is_none() && thinking.is_none() {
        return None;
    }
    let can = [(vision, super::VISION), (thinking, "thinking")];
    Some(can.into_iter().filter(|(yes, _)| *yes == Some(true)).map(|(_, word)| word.to_string()).collect())
}

impl Anthropic {
    pub fn new(config: ProviderConfig, api_key: Option<String>) -> Result<Self> {
        let message = "no API key: save one in the app (Language model), run `vodstudio key set anthropic`, or set \
                       ANTHROPIC_API_KEY";
        let key = api_key.ok_or_else(|| Error::Provider { provider: config.name.clone(), message: message.into() })?;
        Ok(Self { config, http: http_client()?, key, described: Mutex::default() })
    }

    fn request(&self, method: reqwest::Method, path: &str) -> reqwest::RequestBuilder {
        let url = format!("{}{path}", self.config.base_url.trim_end_matches('/'));
        self.http.request(method, url).header("x-api-key", &self.key).header("anthropic-version", API_VERSION)
    }

    fn error(&self, message: String) -> Error {
        Error::Provider { provider: self.config.name.clone(), message }
    }
}

/// `schema` as the API takes it: every object closed (`additionalProperties: false`), and without the keywords it
/// rejects.
fn api_schema(schema: &Value) -> Value {
    match schema {
        Value::Object(fields) => {
            let mut out = Map::new();
            for (k, v) in fields {
                let v = match k.as_str() {
                    _ if UNSUPPORTED.contains(&k.as_str()) => continue,
                    // Property names are kept as they are, whatever they're called.
                    "properties" => match v {
                        Value::Object(props) => {
                            Value::Object(props.iter().map(|(name, s)| (name.clone(), api_schema(s))).collect())
                        }
                        other => other.clone(),
                    },
                    "enum" | "const" => v.clone(),
                    _ => api_schema(v),
                };
                out.insert(k.clone(), v);
            }
            if out.get("type") == Some(&json!("object")) {
                out.insert("additionalProperties".into(), json!(false));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(api_schema).collect()),
        other => other.clone(),
    }
}

#[derive(Debug, Deserialize)]
struct Message {
    #[serde(default)]
    content: Vec<Block>,
    #[serde(default)]
    stop_reason: Option<String>,
    #[serde(default)]
    stop_details: Option<Value>,
    #[serde(default)]
    usage: Option<Usage>,
}

/// A content block: thinking blocks come before the answer's text block.
#[derive(Debug, Deserialize)]
struct Block {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Usage {
    #[serde(default)]
    input_tokens: u32,
    #[serde(default)]
    output_tokens: u32,
    #[serde(default)]
    cache_read_input_tokens: Option<u32>,
    #[serde(default)]
    cache_creation_input_tokens: Option<u32>,
}

#[async_trait]
impl LlmProvider for Anthropic {
    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    fn concurrency(&self) -> usize {
        4
    }

    /// Every model the key can use, page by page.
    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        #[derive(Deserialize)]
        struct Page {
            #[serde(default)]
            data: Vec<Model>,
            #[serde(default)]
            has_more: bool,
            #[serde(default)]
            last_id: Option<String>,
        }
        #[derive(Deserialize)]
        struct Model {
            id: String,
            #[serde(default)]
            max_input_tokens: Option<u32>,
            #[serde(flatten)]
            described: Value,
        }
        let (mut models, mut after) = (vec![], None::<String>);
        loop {
            let path = match &after {
                Some(id) => format!("/v1/models?limit=1000&after_id={id}"),
                None => "/v1/models?limit=1000".into(),
            };
            let resp = self.request(reqwest::Method::GET, &path).send().await;
            let page: Page =
                check(&self.config.name, resp).await?.json().await.map_err(|e| self.error(e.to_string()))?;
            models.extend(page.data.into_iter().map(|m| {
                if let Some(can) = capabilities(&m.described) {
                    self.described.lock().unwrap().insert(m.id.clone(), can);
                }
                ModelInfo {
                    id: m.id,
                    size_bytes: None,
                    context_tokens: m.max_input_tokens,
                    local: false,
                    parameters: None,
                    quantization: None,
                }
            }));
            match page.last_id.filter(|_| page.has_more) {
                Some(id) => after = Some(id),
                None => return Ok(models),
            }
        }
    }

    /// What the Models API says of the model (its `capabilities`), in a listing already read or asked now; a
    /// server at this address that has no such answer leaves it unsaid.
    async fn capabilities(&self, model: &str) -> Result<Option<Vec<String>>> {
        if let Some(can) = self.described.lock().unwrap().get(model) {
            return Ok(Some(can.clone()));
        }
        let resp = self.request(reqwest::Method::GET, &format!("/v1/models/{model}")).send().await;
        let Ok(resp) = check(&self.config.name, resp).await else { return Ok(None) };
        let can = capabilities(&resp.json().await.unwrap_or_default());
        if let Some(can) = &can {
            self.described.lock().unwrap().insert(model.into(), can.clone());
        }
        Ok(can)
    }

    async fn complete_json(&self, req: &JsonRequest) -> Result<JsonResponse> {
        // Pictures first, in order, then the text that asks about them.
        let content = if req.images.is_empty() {
            json!(req.user)
        } else {
            let picture = |p: &Vec<u8>| json!({ "type": "image", "source": { "type": "base64", "media_type": media_type(p), "data": base64(p) } });
            let text = json!({ "type": "text", "text": req.user });
            Value::Array(req.images.iter().map(picture).chain([text]).collect())
        };
        let body = json!({
            "model": req.model,
            "max_tokens": req.max_output_tokens.max(MIN_MAX_TOKENS),
            "system": [{ "type": "text", "text": req.system, "cache_control": { "type": "ephemeral" } }],
            "messages": [{ "role": "user", "content": content }],
            "output_config": { "format": { "type": "json_schema", "schema": api_schema(&req.schema) } },
        });
        let post = self.request(reqwest::Method::POST, "/v1/messages").json(&body);
        let (text, retries) = send(&self.config.name, false, post).await?;
        let message: Message = serde_json::from_str(&text).map_err(|e| self.error(e.to_string()))?;
        match message.stop_reason.as_deref() {
            Some("refusal") => {
                let category = message.stop_details.as_ref().and_then(|d| d.get("category")).and_then(Value::as_str);
                return Err(self.error(format!("the model declined ({})", category.unwrap_or("no category given"))));
            }
            Some("max_tokens") => {
                let cap = req.max_output_tokens.max(MIN_MAX_TOKENS);
                return Err(invalid_reply(&self.config.name, format!("reply cut off at {cap} tokens")));
            }
            _ => {}
        }
        let answer: String =
            message.content.iter().filter(|b| b.kind == "text").filter_map(|b| b.text.as_deref()).collect();
        let value = parse_reply(&self.config.name, &answer)?;
        // The prompt in all: what was read from the cache, written to it, and neither.
        let usage = message.usage;
        let input_tokens = usage.as_ref().map(|u| {
            u.input_tokens + u.cache_read_input_tokens.unwrap_or(0) + u.cache_creation_input_tokens.unwrap_or(0)
        });
        Ok(JsonResponse { value, input_tokens, output_tokens: usage.map(|u| u.output_tokens), retries, tokens: vec![] })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    use axum::http::StatusCode;

    use super::super::mock;
    use super::*;

    fn provider(base_url: String) -> Anthropic {
        let config = ProviderConfig { base_url, ..ProviderConfig::builtin("anthropic").unwrap() };
        Anthropic::new(config, Some("sk-test-key".into())).unwrap()
    }

    fn request() -> JsonRequest {
        JsonRequest {
            model: "claude-opus-5-5".into(),
            system: "Judge the stretch.".into(),
            user: "[0:00:01] hi".into(),
            schema: json!({
                "type": "object",
                "properties": {
                    "score": { "type": "integer", "minimum": 1, "maximum": 5 },
                    "maximum": { "type": "string", "maxLength": 80 },
                    "lines": { "type": "array", "items": { "type": "object", "properties": {} }, "maxItems": 3 },
                },
                "required": ["score"],
            }),
            temperature: 0.2,
            max_output_tokens: 20,
            context_tokens: None,
            probabilities: false,
            images: vec![],
        }
    }

    /// A reply as the API sends it: a thinking block, then the answer.
    fn reply(answer: &str) -> Value {
        json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{ "type": "thinking", "thinking": "", "signature": "x" }, { "type": "text", "text": answer }],
            "stop_reason": "end_turn",
            "usage": { "input_tokens": 12, "output_tokens": 40, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 0 },
        })
    }

    #[test]
    fn schemas_lose_what_the_api_rejects() {
        let s = api_schema(&request().schema);
        assert_eq!(s["properties"]["score"], json!({ "type": "integer" }));
        assert_eq!(s["properties"]["maximum"], json!({ "type": "string" }), "a property may be called anything");
        assert_eq!(s["properties"]["lines"]["items"]["additionalProperties"], json!(false));
        assert_eq!((s["additionalProperties"].clone(), s.get("maxItems")), (json!(false), None));
    }

    #[tokio::test]
    async fn sends_a_cached_prompt_and_reads_the_answer_after_thinking() {
        let (base, log) = mock::serve(Box::new(|_, _| (StatusCode::OK, reply("{\"score\": 4}")))).await;
        let resp = provider(base).complete_json(&request()).await.unwrap();
        assert_eq!(
            (resp.value, resp.input_tokens, resp.output_tokens, resp.retries),
            (json!({"score": 4}), Some(912), Some(40), 0)
        );
        let body = &log.bodies("/v1/messages")[0];
        assert_eq!(body.get("temperature"), None, "API version 2026-10-21 takes no sampling settings");
        assert_eq!(body["max_tokens"], json!(MIN_MAX_TOKENS), "room to think");
        assert_eq!(body["system"][0]["cache_control"], json!({ "type": "ephemeral" }));
        assert_eq!(body["output_config"]["format"]["type"], json!("json_schema"));
        let headers = &log.headers("/v1/messages")[0];
        assert_eq!(
            (headers["x-api-key"].to_str().unwrap(), headers["anthropic-version"].to_str().unwrap()),
            ("sk-test-key", API_VERSION)
        );
    }

    #[tokio::test]
    async fn retries_a_busy_api_and_survives_a_dropped_connection() {
        // Overloaded, then a connection dropped mid-request, then the answer.
        let calls = Arc::new(AtomicU32::new(0));
        let counter = calls.clone();
        let (base, _) = mock::serve(Box::new(move |_, _| match counter.fetch_add(1, Ordering::SeqCst) {
            0 => (
                StatusCode::from_u16(529).unwrap(),
                json!({ "type": "error", "error": { "type": "overloaded_error", "message": "Overloaded" } }),
            ),
            1 => panic!("the server drops this connection"),
            _ => (StatusCode::OK, reply("{\"score\": 2}")),
        }))
        .await;
        let resp = provider(base).complete_json(&request()).await.unwrap();
        assert_eq!((resp.value, resp.retries, calls.load(Ordering::SeqCst)), (json!({"score": 2}), 2, 3));
    }

    #[tokio::test]
    async fn refusals_cutoffs_and_bad_keys_are_reported() {
        let (base, _) = mock::serve(Box::new(|_, body| {
            let reason = if body["messages"][0]["content"] == json!("cut") { "max_tokens" } else { "refusal" };
            let mut r = reply("");
            r["stop_reason"] = json!(reason);
            r["stop_details"] = json!({ "type": "refusal", "category": "cyber" });
            (StatusCode::OK, r)
        }))
        .await;
        let p = provider(base);
        let err = p.complete_json(&request()).await.unwrap_err().to_string();
        assert!(err.contains("declined (cyber)"), "{err}");
        let cut = JsonRequest { user: "cut".into(), ..request() };
        assert!(matches!(p.complete_json(&cut).await, Err(Error::InvalidReply { .. })));
        // A rejected key isn't retried.
        let (base, log) = mock::serve(Box::new(|_, _| {
            (
                StatusCode::UNAUTHORIZED,
                json!({ "type": "error", "error": { "type": "authentication_error", "message": "invalid x-api-key" } }),
            )
        }))
        .await;
        let err = provider(base).complete_json(&request()).await.unwrap_err().to_string();
        assert!(err.contains("invalid x-api-key") && log.bodies("/v1/messages").len() == 1, "{err}");
        assert!(Anthropic::new(ProviderConfig::builtin("anthropic").unwrap(), None).is_err());
    }

    #[tokio::test]
    async fn lists_models_page_by_page() {
        let (base, log) = mock::serve(Box::new(|_, _| {
            let sees = json!({ "image_input": { "supported": true } });
            let model = json!({ "id": "claude-opus-5-5", "max_input_tokens": 1000000, "capabilities": sees });
            (StatusCode::OK, json!({ "data": [model], "has_more": false, "last_id": "claude-opus-5-5" }))
        }))
        .await;
        let p = provider(base);
        let models = p.list_models().await.unwrap();
        assert_eq!(
            (models[0].id.as_str(), models[0].context_tokens, models[0].local),
            ("claude-opus-5-5", Some(1_000_000), false)
        );
        // The listing said whether it reads pictures: asking of it costs no request.
        assert_eq!(p.sees("claude-opus-5-5").await.unwrap(), Some(true));
        assert_eq!(log.0.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn pictures_go_before_the_text_and_the_models_api_says_who_reads_them() {
        let (base, log) = mock::serve(Box::new(|path, _| {
            let described = |sees: bool| json!({ "capabilities": { "image_input": { "supported": sees } } });
            match path {
                "/v1/models/claude-opus-5-5" => (StatusCode::OK, described(true)),
                "/v1/models/a-model-without-sight" => (StatusCode::OK, described(false)),
                "/v1/messages" => (StatusCode::OK, reply("{\"score\": 4}")),
                _ => (
                    StatusCode::NOT_FOUND,
                    json!({ "type": "error", "error": { "type": "not_found_error", "message": "no such model" } }),
                ),
            }
        }))
        .await;
        let p = provider(base);
        assert_eq!(p.sees("claude-opus-5-5").await.unwrap(), Some(true));
        assert_eq!(p.sees("a-model-without-sight").await.unwrap(), Some(false));
        // A server with no answer for the model leaves it unsaid: the model itself is asked before a run shows it
        // a frame.
        assert_eq!(p.sees("a-model-nobody-describes").await.unwrap(), None);
        let frame = vec![0xFF, 0xD8, 0xFF];
        let shown = JsonRequest { images: vec![frame, crate::llm::picture::flat([0, 153, 68])], ..request() };
        p.complete_json(&shown).await.unwrap();
        let content = &log.bodies("/v1/messages")[0]["messages"][0]["content"];
        assert_eq!(
            content[0],
            json!({ "type": "image", "source": { "type": "base64", "media_type": "image/jpeg", "data": "/9j/" } })
        );
        assert_eq!(content[1]["source"]["media_type"], json!("image/png"));
        assert_eq!(content[2], json!({ "type": "text", "text": "[0:00:01] hi" }));
        // Text alone goes as it did.
        p.complete_json(&request()).await.unwrap();
        assert_eq!(log.bodies("/v1/messages")[1]["messages"][0]["content"], json!("[0:00:01] hi"));
    }
}
