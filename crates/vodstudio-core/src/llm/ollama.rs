//! Ollama's native API: `/api/tags` lists the installed models, `/api/show` gives a model's context length and
//! capabilities, `/api/chat` with a JSON-schema `format` gives structured replies, `/api/ps` lists the models in
//! memory, `/api/generate` with `keep_alive: 0` unloads one, `/api/pull` downloads one (streaming its steps) and
//! `/api/delete` deletes one. [`SUGGESTED`] lists models to start with.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    InstallProgress, JsonRequest, JsonResponse, LlmProvider, LoadedModel, ModelInfo, ProviderConfig, check,
    http_client, invalid_reply, is_loopback, parse_reply, send,
};
use crate::cancel::CancelToken;
use crate::{Error, Result};

/// A model suggested for Ollama: what Settings lists to download, with whether it fits the PC.
#[derive(Debug, Clone, Copy, Serialize, ts_rs::TS)]
#[ts(export)]
pub struct Suggested {
    /// The tag Ollama downloads.
    pub id: &'static str,
    /// Download size, bytes.
    pub size: u64,
    /// Parameters and quantization, as Ollama's library describes them.
    pub parameters: &'static str,
    pub quantization: &'static str,
    /// What it suits.
    pub note: &'static str,
    /// Tried with VODStudio.
    pub tested: bool,
    /// How good a pick it is, higher better: what it found when tried, its size class when not.
    pub rank: u8,
}

/// Models to start with, smallest first, as Ollama's library had them when this list was made (December 2026); any
/// other tag downloads by name.
pub const SUGGESTED: &[Suggested] = &[
    Suggested {
        id: "qwen3.5:2b",
        size: 2_683_396_637,
        parameters: "1.9B",
        quantization: "Q8_0",
        note: "For a CPU or a small GPU; rough picks",
        tested: false,
        rank: 1,
    },
    Suggested {
        id: "qwen3.5:4b",
        size: 3_324_173_757,
        parameters: "4.2B",
        quantization: "Q4_K_M",
        note: "For a GPU with less memory",
        tested: false,
        rank: 2,
    },
    Suggested {
        id: "qwen3.5:9b",
        size: 6_550_825_373,
        parameters: "9.0B",
        quantization: "Q4_K_M",
        note: "Finds the most moments of the local models tried",
        tested: true,
        rank: 3,
    },
    Suggested {
        id: "gemma4:e4b",
        size: 6_583_656_264,
        parameters: "7.5B",
        quantization: "Q4_K_M",
        note: "Fast; finds fewer moments than qwen3.5:9b",
        tested: true,
        rank: 2,
    },
    Suggested {
        id: "gemma4:12b",
        size: 8_021_618_699,
        parameters: "11.9B",
        quantization: "Q4_K_M",
        note: "For a GPU with more memory",
        tested: false,
        rank: 3,
    },
    Suggested {
        id: "qwen3.5:27b",
        size: 17_478_556_413,
        parameters: "26.9B",
        quantization: "Q4_K_M",
        note: "For a large GPU",
        tested: false,
        rank: 4,
    },
];

/// Ollama's error for a name its library doesn't have, said plainly when the name has no tag and isn't a
/// Hugging Face one: it's likely a family name to search for.
fn unknown_name(model: &str, error: String) -> String {
    if error.contains("file does not exist") && !model.contains([':', '/']) {
        format!("Ollama's library has no model called {model}: search for it")
    } else {
        error
    }
}

/// One line of `/api/pull`'s stream: a step, or the error that ended the download.
fn pull_step(line: &[u8]) -> std::result::Result<Option<InstallProgress>, String> {
    #[derive(Deserialize)]
    struct Step {
        #[serde(default)]
        status: String,
        total: Option<u64>,
        completed: Option<u64>,
        error: Option<String>,
    }
    let line = String::from_utf8_lossy(line);
    let line = line.trim();
    if line.is_empty() {
        return Ok(None);
    }
    let step: Step = serde_json::from_str(line).map_err(|e| format!("unreadable reply {line:?}: {e}"))?;
    match step.error {
        Some(e) => Err(e),
        None => Ok(Some(InstallProgress { status: step.status, completed: step.completed, total: step.total })),
    }
}

pub struct Ollama {
    config: ProviderConfig,
    http: reqwest::Client,
    models: Mutex<HashMap<String, Shown>>,
}

/// What `/api/show` says about a model, plus what this session learned about it.
#[derive(Debug, Clone, Copy, Default)]
struct Shown {
    /// The context length the model was trained for: the most `num_ctx` can usefully be.
    context_length: Option<u32>,
    /// Thinking models get `think: false`: selection wants the verdict, not a page of reasoning first.
    thinking: bool,
    /// Reads pictures sent with a request.
    vision: bool,
    /// A context size that turned out to be needed; later calls use at least this, so the model isn't
    /// reloaded back and forth (Ollama reloads whenever `num_ctx` changes).
    context_floor: u32,
}

impl Ollama {
    pub fn new(config: ProviderConfig) -> Result<Self> {
        Ok(Self { config, http: http_client()?, models: Mutex::default() })
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.config.base_url.trim_end_matches('/'))
    }

    fn error(&self, message: String) -> Error {
        Error::Provider { provider: self.config.name.clone(), message }
    }

    async fn show(&self, model: &str) -> Result<Shown> {
        if let Some(s) = self.models.lock().unwrap().get(model) {
            return Ok(*s);
        }
        #[derive(Deserialize)]
        struct Show {
            #[serde(default)]
            capabilities: Vec<String>,
            #[serde(default)]
            model_info: HashMap<String, Value>,
        }
        let resp = self.http.post(self.url("/api/show")).json(&json!({ "model": model })).send().await;
        let show: Show = check(&self.config.name, resp).await?.json().await.map_err(|e| self.error(e.to_string()))?;
        let arch = show.model_info.get("general.architecture").and_then(Value::as_str).unwrap_or_default();
        let context_length = show
            .model_info
            .get(&format!("{arch}.context_length"))
            .and_then(Value::as_u64)
            .map(|n| n.min(u64::from(u32::MAX)) as u32);
        let shown = Shown {
            context_length,
            thinking: show.capabilities.iter().any(|c| c == "thinking"),
            vision: show.capabilities.iter().any(|c| c == "vision"),
            context_floor: 0,
        };
        self.models.lock().unwrap().insert(model.into(), shown);
        Ok(shown)
    }

    /// One chat request, and the retries it took.
    async fn chat(&self, req: &JsonRequest, num_ctx: u32, thinking: bool) -> Result<(ChatReply, u32)> {
        let mut body = json!({
            "model": req.model,
            "messages": [
                { "role": "system", "content": req.system },
                { "role": "user", "content": req.user },
            ],
            "stream": false,
            "format": req.schema,
            // A model's own defaults stay in force for what a request doesn't set. Its penalties are sent as none:
            // with them, the digits and words just read are less likely to be written (a score, a copied line).
            "options": {
                "num_ctx": num_ctx,
                "temperature": req.temperature,
                "num_predict": req.max_output_tokens,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "repeat_penalty": 1.0,
            },
        });
        if thinking {
            body["think"] = json!(false);
        }
        if req.probabilities {
            body["logprobs"] = json!(true);
            body["top_logprobs"] = json!(20);
        }
        if !req.images.is_empty() {
            let pictures: Vec<String> = req.images.iter().map(|jpeg| base64(jpeg)).collect();
            body["messages"][1]["images"] = json!(pictures);
        }
        let local = is_loopback(&self.config.base_url);
        let sent = send(&self.config.name, local, self.http.post(self.url("/api/chat")).json(&body)).await;
        let (text, retries) = match sent {
            // The model wrote one token over and over until Ollama stopped it, and says so as a server error. It is
            // a reply gone wrong, not a runtime that failed: asked again (sampled, when it was greedy), and if it
            // stays so it costs one answer, not the run.
            Err(Error::Provider { provider, message }) if message.contains("token repeat limit") => {
                return Err(invalid_reply(&provider, "the model repeated itself until its runtime stopped it".into()));
            }
            sent => sent?,
        };
        let reply = serde_json::from_str(&text).map_err(|e| self.error(e.to_string()))?;
        Ok((reply, retries))
    }
}

/// Standard base64 with padding: how a picture travels in a request.
fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().enumerate().fold(0u32, |n, (i, &b)| n | (u32::from(b) << (16 - 8 * i)));
        for i in 0..4 {
            out.push(if i <= chunk.len() { ALPHABET[(n >> (18 - 6 * i)) as usize & 63] as char } else { '=' });
        }
    }
    out
}

#[derive(Debug, Deserialize)]
struct ChatReply {
    message: ChatMessage,
    #[serde(default)]
    prompt_eval_count: Option<u32>,
    #[serde(default)]
    eval_count: Option<u32>,
    #[serde(default)]
    done_reason: Option<String>,
    /// The tokens written, with their alternatives (asked for with `logprobs`).
    #[serde(default)]
    logprobs: Option<Vec<ChatToken>>,
}

#[derive(Debug, Deserialize)]
struct ChatToken {
    token: String,
    #[serde(default)]
    top_logprobs: Vec<ChatAlternative>,
}

#[derive(Debug, Deserialize)]
struct ChatAlternative {
    token: String,
    logprob: f32,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    #[serde(default)]
    content: String,
    /// What the model reasoned before its reply, when it did.
    #[serde(default)]
    thinking: Option<String>,
}

#[async_trait]
impl LlmProvider for Ollama {
    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    async fn sees(&self, model: &str) -> Result<bool> {
        Ok(self.show(model).await?.vision)
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        #[derive(Deserialize)]
        struct Tags {
            #[serde(default)]
            models: Vec<Tag>,
        }
        #[derive(Deserialize)]
        struct Tag {
            name: String,
            #[serde(default)]
            size: Option<u64>,
            #[serde(default)]
            details: Details,
        }
        #[derive(Default, Deserialize)]
        struct Details {
            parameter_size: Option<String>,
            quantization_level: Option<String>,
        }
        let resp = self.http.get(self.url("/api/tags")).send().await;
        let tags: Tags = check(&self.config.name, resp).await?.json().await.map_err(|e| self.error(e.to_string()))?;
        Ok(tags
            .models
            .into_iter()
            .map(|t| ModelInfo {
                id: t.name,
                size_bytes: t.size,
                context_tokens: None,
                local: true,
                parameters: t.details.parameter_size,
                quantization: t.details.quantization_level,
            })
            .collect())
    }

    async fn loaded(&self) -> Result<Vec<LoadedModel>> {
        #[derive(Deserialize)]
        struct Ps {
            #[serde(default)]
            models: Vec<Running>,
        }
        #[derive(Deserialize)]
        struct Running {
            name: String,
            #[serde(default)]
            size: u64,
            #[serde(default)]
            size_vram: u64,
            #[serde(default)]
            context_length: Option<u32>,
        }
        let resp = self.http.get(self.url("/api/ps")).send().await;
        let ps: Ps = check(&self.config.name, resp).await?.json().await.map_err(|e| self.error(e.to_string()))?;
        Ok(ps
            .models
            .into_iter()
            .map(|m| LoadedModel {
                id: m.name,
                size_bytes: m.size,
                vram_bytes: m.size_vram,
                context_tokens: m.context_length,
            })
            .collect())
    }

    async fn release(&self, model: &str) -> Result<bool> {
        let body = json!({ "model": model, "keep_alive": 0 });
        let resp = self.http.post(self.url("/api/generate")).json(&body).send().await;
        check(&self.config.name, resp).await.map(|_| true)
    }

    async fn pull(
        &self,
        model: &str,
        progress: &(dyn Fn(InstallProgress) + Send + Sync),
        cancel: &CancelToken,
    ) -> Result<()> {
        // No limit on the whole of it (a model is gigabytes); one that sends nothing for minutes has stalled.
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .read_timeout(Duration::from_secs(300))
            .build()
            .map_err(|e| self.error(e.to_string()))?;
        let resp = http.post(self.url("/api/pull")).json(&json!({ "model": model, "stream": true })).send().await;
        let mut resp = check(&self.config.name, resp).await?;
        let (mut pending, mut done) = (Vec::new(), false);
        let mut step = |line: &[u8]| -> Result<()> {
            if let Some(p) = pull_step(line).map_err(|e| self.error(unknown_name(model, e)))? {
                done = p.status == "success";
                progress(p);
            }
            Ok(())
        };
        // Stopping drops the connection, which stops Ollama's download; it keeps what it has for next time.
        while let Some(chunk) = resp.chunk().await.map_err(|e| self.error(e.to_string()))? {
            cancel.check()?;
            pending.extend_from_slice(&chunk);
            while let Some(end) = pending.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = pending.drain(..=end).collect();
                step(&line)?;
            }
        }
        step(&pending)?;
        if done { Ok(()) } else { Err(self.error(format!("download of {model} stopped before it finished"))) }
    }

    async fn delete(&self, model: &str) -> Result<bool> {
        let resp = self.http.delete(self.url("/api/delete")).json(&json!({ "model": model })).send().await;
        match resp {
            Ok(r) if r.status() == reqwest::StatusCode::NOT_FOUND => Ok(false),
            resp => check(&self.config.name, resp).await.map(|_| true),
        }
    }

    async fn complete_json(&self, req: &JsonRequest) -> Result<JsonResponse> {
        let shown = self.show(&req.model).await?;
        let most = shown.context_length.unwrap_or(u32::MAX);
        let mut num_ctx = req.context_tokens.unwrap_or_else(|| req.context_needed()).max(shown.context_floor).min(most);
        for attempt in 0..2 {
            let (reply, retries) = self.chat(req, num_ctx, shown.thinking).await?;
            // Ollama cuts a prompt that doesn't fit without saying so. A (nearly) full context means it may
            // have: run it again with more room, and keep that size for the rest of the session. A prompt that
            // fit says how big it is (pictures cost what the model makes of them): room for it and the reply.
            // One that filled the context alone may have been cut: twice the room.
            let prompt = reply.prompt_eval_count.unwrap_or(0);
            let nearly_full = |tokens: u32| tokens >= num_ctx / 20 * 19;
            if nearly_full(prompt + reply.eval_count.unwrap_or(0)) {
                if attempt == 0 && num_ctx < most {
                    let room = match nearly_full(prompt) {
                        true => num_ctx.saturating_mul(2),
                        false => crate::llm::context_for(prompt as usize * 3, req.max_output_tokens),
                    };
                    num_ctx = room.max(num_ctx.saturating_add(1024)).min(most);
                    if let Some(s) = self.models.lock().unwrap().get_mut(&req.model) {
                        s.context_floor = num_ctx;
                    }
                    continue;
                }
                return Err(self.error(format!("the prompt does not fit in the model's context ({num_ctx} tokens)")));
            }
            if reply.done_reason.as_deref() == Some("length") {
                let thought = reply.message.thinking.as_deref().is_some_and(|t| !t.trim().is_empty());
                let message = match thought && reply.message.content.trim().is_empty() {
                    true => format!(
                        "{} thought for all of its {} tokens and gave no reply: it thinks even when asked not to",
                        req.model, req.max_output_tokens
                    ),
                    false => format!("reply cut off at {} tokens", req.max_output_tokens),
                };
                return Err(invalid_reply(&self.config.name, message));
            }
            let value = parse_reply(&self.config.name, &reply.message.content)?;
            let (input_tokens, output_tokens) = (reply.prompt_eval_count, reply.eval_count);
            let tokens = reply.logprobs.unwrap_or_default().into_iter().map(|t| crate::llm::TokenChoice {
                token: t.token,
                alternatives: t.top_logprobs.into_iter().map(|a| (a.token, a.logprob)).collect(),
            });
            return Ok(JsonResponse { value, input_tokens, output_tokens, retries, tokens: tokens.collect() });
        }
        unreachable!("the second attempt returns")
    }
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use serde_json::json;

    use super::*;
    use crate::llm::ProviderKind;
    use crate::llm::mock::{self, Reply};

    fn request(context_tokens: Option<u32>) -> JsonRequest {
        JsonRequest {
            model: "judge:9b".into(),
            system: "rubric".into(),
            user: "[0:00:01] hello".into(),
            schema: json!({"type": "object", "properties": {"score": {"type": "integer"}}, "required": ["score"]}),
            temperature: 0.2,
            max_output_tokens: 300,
            context_tokens,
            probabilities: false,
            images: vec![],
        }
    }

    /// A runtime with one model; `chat` answers /api/chat given the request body.
    fn runtime(thinking: bool, context_length: u64, chat: fn(&Value) -> Value) -> Reply {
        Box::new(move |path, body| match path {
            "/api/show" => {
                let caps = if thinking { json!(["completion", "thinking"]) } else { json!(["completion"]) };
                let info = json!({"general.architecture": "qwen35", "qwen35.context_length": context_length});
                (StatusCode::OK, json!({"capabilities": caps, "model_info": info}))
            }
            "/api/chat" => (StatusCode::OK, chat(body)),
            "/api/tags" => (StatusCode::OK, json!({"models": [{"name": "judge:9b", "size": 6594474711u64}]})),
            _ => (StatusCode::NOT_FOUND, json!({"error": "no route"})),
        })
    }

    fn ok_reply(_: &Value) -> Value {
        json!({"message": {"role": "assistant", "content": "{\"score\": 2}"}, "prompt_eval_count": 900,
               "eval_count": 12, "done_reason": "stop"})
    }

    #[tokio::test]
    async fn pulls_with_progress_and_deletes() {
        let lines = |steps: &[Value]| Value::String(steps.iter().map(|l| format!("{l}\n")).collect());
        let reply: Reply = Box::new(move |path, body| match (path, body["model"].as_str().unwrap_or_default()) {
            ("/api/pull", "small:1b") => (
                StatusCode::OK,
                lines(&[
                    json!({"status": "pulling manifest"}),
                    json!({"status": "pulling abc", "digest": "sha256:abc", "total": 100, "completed": 40}),
                    json!({"status": "pulling abc", "digest": "sha256:abc", "total": 100, "completed": 100}),
                    json!({"status": "success"}),
                ]),
            ),
            ("/api/pull", "cut:1b") => (StatusCode::OK, lines(&[json!({"status": "pulling manifest"})])),
            ("/api/pull", _) => {
                (StatusCode::OK, lines(&[json!({"error": "pull model manifest: file does not exist"})]))
            }
            ("/api/delete", "small:1b") => (StatusCode::OK, json!({})),
            _ => (StatusCode::NOT_FOUND, json!({"error": "not found"})),
        });
        let (ollama, log) = ollama(reply).await;
        let seen = Mutex::new(vec![]);
        ollama.pull("small:1b", &|p| seen.lock().unwrap().push(p), &CancelToken::new()).await.unwrap();
        let seen = seen.into_inner().unwrap();
        assert_eq!(seen.len(), 4);
        assert_eq!((seen[1].completed, seen[1].total, seen[3].status.as_str()), (Some(40), Some(100), "success"));
        assert_eq!(log.bodies("/api/pull")[0], json!({"model": "small:1b", "stream": true}));
        // The error a line carries is the error; a stream that stops short is one too.
        let err = ollama.pull("nope:1b", &|_| (), &CancelToken::new()).await.unwrap_err().to_string();
        assert!(err.contains("file does not exist"), "{err}");
        let err = ollama.pull("deepseek", &|_| (), &CancelToken::new()).await.unwrap_err().to_string();
        assert!(err.contains("no model called deepseek: search for it"), "{err}");
        let err = ollama.pull("cut:1b", &|_| (), &CancelToken::new()).await.unwrap_err().to_string();
        assert!(err.contains("stopped before it finished"), "{err}");
        assert!(ollama.delete("small:1b").await.unwrap());
        assert!(!ollama.delete("nope:1b").await.unwrap());
    }

    #[test]
    fn suggested_models_are_smallest_first() {
        assert!(SUGGESTED.windows(2).all(|w| w[0].size <= w[1].size));
        assert!(SUGGESTED.iter().any(|m| m.tested));
    }

    async fn ollama(reply: Reply) -> (Ollama, mock::Recorded) {
        let (base, log) = mock::serve(reply).await;
        let cfg = ProviderConfig {
            name: "Ollama (local)".into(),
            kind: ProviderKind::Ollama,
            base_url: base,
            keychain_entry: None,
        };
        (Ollama::new(cfg).unwrap(), log)
    }

    #[tokio::test]
    async fn sends_schema_format_context_and_no_thinking() {
        let (o, log) = ollama(runtime(true, 262_144, ok_reply)).await;
        let resp = o.complete_json(&request(Some(4096))).await.unwrap();
        assert_eq!(resp.value, json!({"score": 2}));
        assert_eq!((resp.input_tokens, resp.output_tokens), (Some(900), Some(12)));
        let body = &log.bodies("/api/chat")[0];
        assert_eq!(body["format"], request(None).schema);
        assert_eq!((body["stream"].clone(), body["think"].clone()), (json!(false), json!(false)));
        let decoding = json!({"num_ctx": 4096, "temperature": 0.2f32, "num_predict": 300, "presence_penalty": 0.0,
            "frequency_penalty": 0.0, "repeat_penalty": 1.0});
        assert_eq!(body["options"], decoding);
        assert_eq!(body["messages"][0], json!({"role": "system", "content": "rubric"}));
        // The model's details are asked for once.
        o.complete_json(&request(Some(4096))).await.unwrap();
        assert_eq!(log.bodies("/api/show").len(), 1);
    }

    #[test]
    fn pictures_travel_as_base64() {
        assert_eq!(
            (base64(b""), base64(b"f"), base64(b"fo"), base64(b"foo")),
            ("".into(), "Zg==".into(), "Zm8=".into(), "Zm9v".into())
        );
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64(&[0xff, 0xd8, 0xff, 0xe0]), "/9j/4A==");
    }

    #[tokio::test]
    async fn pictures_go_with_the_user_message_to_a_model_that_reads_them() {
        let caps = |sees: bool| -> Reply {
            Box::new(move |path, body| match path {
                "/api/show" => {
                    let caps = if sees { json!(["completion", "vision"]) } else { json!(["completion"]) };
                    (
                        StatusCode::OK,
                        json!({"capabilities": caps, "model_info": {"general.architecture": "x", "x.context_length": 8192}}),
                    )
                }
                "/api/chat" => (StatusCode::OK, ok_reply(body)),
                _ => (StatusCode::NOT_FOUND, json!({"error": "no route"})),
            })
        };
        let (o, log) = ollama(caps(true)).await;
        assert!(o.sees("judge:9b").await.unwrap());
        let shown = JsonRequest { images: vec![b"foo".to_vec(), b"f".to_vec()], ..request(Some(4096)) };
        o.complete_json(&shown).await.unwrap();
        assert_eq!(log.bodies("/api/chat")[0]["messages"][1]["images"], json!(["Zm9v", "Zg=="]));
        o.complete_json(&request(Some(4096))).await.unwrap();
        assert!(log.bodies("/api/chat")[1]["messages"][1].get("images").is_none());
        let (blind, _) = ollama(caps(false)).await;
        assert!(!blind.sees("judge:9b").await.unwrap());
    }

    #[tokio::test]
    async fn asks_for_token_alternatives_and_returns_them() {
        fn weighed(_: &Value) -> Value {
            json!({"message": {"role": "assistant", "content": "{\"score\": 2}"}, "done_reason": "stop",
                   "logprobs": [
                       {"token": "{\"score\": ", "logprob": -0.1, "top_logprobs": []},
                       {"token": "2", "logprob": -0.4,
                        "top_logprobs": [{"token": "2", "logprob": -0.4}, {"token": "4", "logprob": -1.2}]},
                       {"token": "}", "logprob": -0.1}]})
        }
        let (o, log) = ollama(runtime(true, 262_144, weighed)).await;
        let resp = o.complete_json(&JsonRequest { probabilities: true, ..request(Some(4096)) }).await.unwrap();
        let body = &log.bodies("/api/chat")[0];
        assert_eq!((body["logprobs"].clone(), body["top_logprobs"].clone()), (json!(true), json!(20)));
        assert_eq!(resp.tokens.len(), 3);
        assert_eq!(resp.tokens[1].alternatives, [("2".to_string(), -0.4), ("4".to_string(), -1.2)]);
        // Not asked for: not sent, none returned.
        let (o, log) = ollama(runtime(true, 262_144, ok_reply)).await;
        assert!(o.complete_json(&request(Some(4096))).await.unwrap().tokens.is_empty());
        assert!(log.bodies("/api/chat")[0].get("logprobs").is_none());
    }

    #[tokio::test]
    async fn no_think_flag_for_other_models_and_context_capped() {
        let (o, log) = ollama(runtime(false, 2048, ok_reply)).await;
        o.complete_json(&request(Some(8192))).await.unwrap();
        let body = &log.bodies("/api/chat")[0];
        assert!(body.get("think").is_none());
        assert_eq!(body["options"]["num_ctx"], 2048);
    }

    #[tokio::test]
    async fn context_sized_from_the_prompt_when_not_given() {
        let (o, log) = ollama(runtime(true, 262_144, ok_reply)).await;
        o.complete_json(&request(None)).await.unwrap();
        assert_eq!(log.bodies("/api/chat")[0]["options"]["num_ctx"], 2048);
    }

    #[tokio::test]
    async fn a_full_context_is_retried_with_more_room_and_remembered() {
        // Pretends the prompt filled whatever context it was given until it gets 8192.
        let (o, log) = ollama(runtime(true, 262_144, |body| {
            let num_ctx = body["options"]["num_ctx"].as_u64().unwrap();
            let prompt = if num_ctx < 8192 { num_ctx } else { 5000 };
            json!({"message": {"content": "{\"score\": 3}"}, "prompt_eval_count": prompt, "eval_count": 0,
                   "done_reason": "stop"})
        }))
        .await;
        assert_eq!(o.complete_json(&request(Some(4096))).await.unwrap().value, json!({"score": 3}));
        o.complete_json(&request(Some(4096))).await.unwrap();
        let ctx: Vec<_> = log.bodies("/api/chat").iter().map(|b| b["options"]["num_ctx"].as_u64().unwrap()).collect();
        assert_eq!(ctx, [4096, 8192, 8192]);
    }

    #[tokio::test]
    async fn a_reply_that_ran_out_of_room_gets_the_room_its_prompt_needs() {
        // Pictures cost more tokens than was reckoned: the prompt fits, the reply runs into the end of the context.
        let (o, log) = ollama(runtime(true, 262_144, |body| {
            let (reply, reason) = match body["options"]["num_ctx"].as_u64().unwrap() {
                6144 => (644, "length"),
                _ => (400, "stop"),
            };
            json!({"message": {"content": "{\"score\": 3}"}, "prompt_eval_count": 5500, "eval_count": reply,
                   "done_reason": reason})
        }))
        .await;
        let shown = JsonRequest { max_output_tokens: 1100, ..request(Some(6144)) };
        assert_eq!(o.complete_json(&shown).await.unwrap().value, json!({"score": 3}));
        o.complete_json(&shown).await.unwrap();
        let ctx: Vec<_> = log.bodies("/api/chat").iter().map(|b| b["options"]["num_ctx"].as_u64().unwrap()).collect();
        // 5500 + 1100 + 256 tokens, in whole thousands of 1024: not twice 6144.
        assert_eq!(ctx, [6144, 7168, 7168]);
    }

    #[tokio::test]
    async fn a_model_that_only_thinks_is_named_as_such() {
        let (o, _) = ollama(runtime(true, 262_144, |_| {
            json!({"message": {"content": "", "thinking": "Frame 1: a field"}, "prompt_eval_count": 100,
                   "eval_count": 300, "done_reason": "length"})
        }))
        .await;
        let err = o.complete_json(&request(Some(4096))).await.unwrap_err();
        assert!(matches!(err, Error::InvalidReply { .. }), "{err}");
        assert!(err.to_string().ends_with("it thinks even when asked not to"), "{err}");
    }

    #[tokio::test]
    async fn a_reply_stopped_for_repeating_itself_is_invalid_not_a_failed_runtime() {
        let (o, log) = ollama(Box::new(|path, _| match path {
            "/api/show" => (StatusCode::OK, json!({"capabilities": ["completion"], "model_info": {}})),
            _ => {
                (StatusCode::INTERNAL_SERVER_ERROR, json!({"error": "prediction aborted, token repeat limit reached"}))
            }
        }))
        .await;
        let err = o.complete_json(&request(Some(4096))).await.unwrap_err();
        assert!(matches!(err, Error::InvalidReply { .. }), "{err}");
        assert!(err.to_string().contains("repeated itself"), "{err}");
        assert_eq!(log.bodies("/api/chat").len(), 1);
    }

    #[tokio::test]
    async fn a_cut_off_reply_is_invalid() {
        let (o, _) = ollama(runtime(true, 262_144, |_| {
            json!({"message": {"content": "{\"score\": "}, "prompt_eval_count": 100, "eval_count": 300,
                   "done_reason": "length"})
        }))
        .await;
        let err = o.complete_json(&request(Some(4096))).await.unwrap_err();
        assert!(matches!(err, Error::InvalidReply { .. }), "{err}");
    }

    #[tokio::test]
    async fn lists_installed_models() {
        let (o, _) = ollama(runtime(true, 262_144, ok_reply)).await;
        let models = o.list_models().await.unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(
            (models[0].id.as_str(), models[0].size_bytes, models[0].local),
            ("judge:9b", Some(6594474711), true)
        );
    }

    #[tokio::test]
    async fn lists_loaded_models_and_unloads_one() {
        let (o, log) = ollama(Box::new(|path, _| match path {
            "/api/ps" => (
                StatusCode::OK,
                json!({"models": [{"name": "judge:9b", "model": "judge:9b", "size": 7_000_000_000u64,
                       "size_vram": 5_000_000_000u64, "context_length": 8192, "expires_at": "2026-12-19T18:00:00Z"}]}),
            ),
            "/api/generate" => (StatusCode::OK, json!({"model": "judge:9b", "done": true, "done_reason": "unload"})),
            _ => (StatusCode::NOT_FOUND, json!({"error": "no route"})),
        }))
        .await;
        let loaded = o.loaded().await.unwrap();
        let expected = LoadedModel {
            id: "judge:9b".into(),
            size_bytes: 7_000_000_000,
            vram_bytes: 5_000_000_000,
            context_tokens: Some(8192),
        };
        assert_eq!(loaded, [expected]);
        assert!(o.release("judge:9b").await.unwrap());
        assert_eq!(log.bodies("/api/generate"), [json!({"model": "judge:9b", "keep_alive": 0})]);
    }

    #[tokio::test]
    async fn unknown_model_reports_ollamas_message() {
        let (o, _) =
            ollama(Box::new(|_, _| (StatusCode::NOT_FOUND, json!({"error": "model 'judge:9b' not found"})))).await;
        let err = o.complete_json(&request(None)).await.unwrap_err();
        assert!(err.to_string().contains("model 'judge:9b' not found"), "{err}");
    }
}
