//! Model providers. Local models and frontier APIs sit behind one trait, so any model the user picks in the
//! app can do the selection work. Subscriptions (Claude Max, ChatGPT, ...) are not API keys: they plug in
//! through the agent API instead, with the user's own agent driving VODStudio (docs/ARCHITECTURE.md).

mod anthropic;
pub mod keys;
mod ollama;
mod openai_compatible;
mod picture;

use std::str::FromStr;
use std::time::Duration;

use async_trait::async_trait;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

pub use anthropic::Anthropic;
pub use ollama::{Ollama, SUGGESTED, Suggested};
pub use openai_compatible::OpenAiCompatible;

use crate::cancel::CancelToken;
use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    /// Ollama's native API (local; lists installed models, handles GPU offload).
    Ollama,
    /// Any OpenAI-compatible endpoint: OpenAI, LM Studio, llama.cpp server, vLLM, Gemini's compatibility
    /// endpoint, and other hosted models that speak it.
    OpenAiCompatible,
    /// Anthropic Messages API (Claude).
    Anthropic,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    /// User-facing name, e.g. "Ollama (local)" or "Claude".
    pub name: String,
    pub kind: ProviderKind,
    pub base_url: String,
    /// Key name in the OS keychain; keys are never stored in settings files.
    #[serde(default)]
    pub keychain_entry: Option<String>,
}

impl ProviderConfig {
    /// The providers VODStudio knows, by the id `provider/model` references use, in the order the app lists them:
    /// `ollama` (honours `OLLAMA_HOST`), `lmstudio` and `llamacpp` (their default local ports), and the APIs
    /// `anthropic`, `openai` and `gemini` (its OpenAI-compatible endpoint), whose keys come from the OS keychain
    /// ([`keys`]).
    fn known() -> Vec<(&'static str, Self)> {
        let local =
            |name: &str, kind, base_url: String| Self { name: name.into(), kind, base_url, keychain_entry: None };
        let api = |id: &str, name: &str, kind, base_url: &str| Self {
            name: name.into(),
            kind,
            base_url: base_url.into(),
            keychain_entry: Some(id.into()),
        };
        vec![
            ("ollama", local("Ollama (local)", ProviderKind::Ollama, ollama_base_url())),
            ("lmstudio", local("LM Studio (local)", ProviderKind::OpenAiCompatible, "http://127.0.0.1:1234/v1".into())),
            (
                "llamacpp",
                local("llama.cpp server (local)", ProviderKind::OpenAiCompatible, "http://127.0.0.1:8080/v1".into()),
            ),
            (
                "anthropic",
                api("anthropic", "Claude (Anthropic API)", ProviderKind::Anthropic, "https://api.anthropic.com"),
            ),
            ("openai", api("openai", "OpenAI API", ProviderKind::OpenAiCompatible, "https://api.openai.com/v1")),
            (
                "gemini",
                api(
                    "gemini",
                    "Gemini API",
                    ProviderKind::OpenAiCompatible,
                    "https://generativelanguage.googleapis.com/v1beta/openai",
                ),
            ),
        ]
    }

    /// A provider VODStudio knows ([`Self::known`]).
    pub fn builtin(id: &str) -> Option<Self> {
        Self::known().into_iter().find(|(known, _)| *known == id).map(|(_, config)| config)
    }

    /// A built-in provider (its base URL replaced when one is given), or any OpenAI-compatible server at `base_url`,
    /// named by its address.
    pub fn resolve(id: &str, base_url: Option<&str>) -> Result<Self> {
        let given = match base_url.map(str::trim).filter(|u| !u.is_empty()) {
            Some(url) => Some(address(id, url)?),
            None => None,
        };
        match (Self::builtin(id), given) {
            (Some(cfg), None) => Ok(cfg),
            (Some(cfg), Some(url)) => Ok(Self { base_url: url, ..cfg }),
            // A server elsewhere may want a key, its own (`server:api.deepseek.com`); one on this machine doesn't.
            (None, Some(url)) => {
                let server = server_name(&url);
                Ok(Self {
                    name: server.clone().unwrap_or_else(|| id.into()),
                    kind: ProviderKind::OpenAiCompatible,
                    keychain_entry: server.filter(|_| !is_loopback(&url)).map(|s| format!("server:{s}")),
                    base_url: url,
                })
            }
            (None, None) => Err(Error::Provider {
                provider: id.into(),
                message: "unknown provider: use ollama, lmstudio or llamacpp, or give a base URL".into(),
            }),
        }
    }

    /// Whether it runs on this machine: what a run sends it (a transcript's lines, a video's frames) stays here.
    pub fn local(&self) -> bool {
        is_loopback(&self.base_url)
    }

    /// Builds the adapter, with `api_key`, else the key the OS keychain (or the environment) has for it.
    pub fn connect(&self, api_key: Option<String>) -> Result<Box<dyn LlmProvider>> {
        let api_key = match (api_key, &self.keychain_entry) {
            (Some(key), _) => Some(key),
            (None, Some(entry)) => match keys::api_key(entry) {
                Ok(found) => found.map(|(key, _)| key),
                // A server that speaks OpenAI's API may need no key: without a keychain (a Linux box with no
                // Secret Service), go on without one rather than fail.
                Err(_) if self.kind == ProviderKind::OpenAiCompatible => None,
                Err(e) => return Err(e),
            },
            (None, None) => None,
        };
        match self.kind {
            ProviderKind::Ollama => Ok(Box::new(Ollama::new(self.clone())?)),
            ProviderKind::OpenAiCompatible => Ok(Box::new(OpenAiCompatible::new(self.clone(), api_key)?)),
            ProviderKind::Anthropic => Ok(Box::new(Anthropic::new(self.clone(), api_key)?)),
        }
    }
}

/// A provider as VODStudio describes it to the app: its name, where it runs unless told, whether it takes a key,
/// whether its runtime installs models.
#[derive(Debug, Clone, PartialEq, Serialize, ts_rs::TS)]
#[ts(export)]
pub struct ProviderInfo {
    /// What `provider/model` references name it by.
    pub id: String,
    pub name: String,
    /// Where it runs unless told; none: it needs an address (another server).
    pub base_url: Option<String>,
    /// It runs on this machine unless told otherwise.
    pub local: bool,
    /// It takes an API key wherever it runs (another server elsewhere may take one too: `ProviderConfig::resolve`).
    pub key: bool,
    /// The environment variable that can hold its key.
    pub env_var: Option<String>,
    /// Its runtime installs and deletes models, and says which are loaded (Ollama).
    pub installs: bool,
}

/// What a model that reads pictures can do, in the words runtimes and Ollama's library use for it.
pub const VISION: &str = "vision";

/// The id the app gives another server, one VODStudio knows by its address only.
pub const OTHER_SERVER: &str = "custom";

/// The providers VODStudio knows, in the order the app lists them, then another server ([`OTHER_SERVER`]).
pub fn providers() -> Vec<ProviderInfo> {
    let known = ProviderConfig::known().into_iter().map(|(id, config)| ProviderInfo {
        id: id.into(),
        local: is_loopback(&config.base_url),
        key: config.keychain_entry.is_some(),
        env_var: keys::env_var(id).map(str::to_string),
        installs: config.kind == ProviderKind::Ollama,
        name: config.name,
        base_url: Some(config.base_url),
    });
    let other = ProviderInfo {
        id: OTHER_SERVER.into(),
        name: "Other provider or server".into(),
        base_url: None,
        local: false,
        key: false,
        env_var: None,
        installs: false,
    };
    known.chain([other]).collect()
}

/// An address as typed (`api.deepseek.com`, `192.168.1.5:11434`), with its scheme: as given, else `http://` for this
/// machine and a local network (a bare name, a private address, `.local`, `.lan`) and `https://` for the rest; one
/// that isn't an address is refused, saying so.
fn address(provider: &str, typed: &str) -> Result<String> {
    let url = if typed.contains("://") {
        typed.to_string()
    } else {
        let host = typed.split(['/', '?']).next().unwrap_or(typed);
        let name = match host.rsplit_once(':') {
            Some((name, port)) if port.chars().all(|c| c.is_ascii_digit()) => name,
            _ => host,
        };
        let name = name.trim_start_matches('[').trim_end_matches(']');
        let local = !name.contains('.')
            || name.ends_with(".local")
            || name.ends_with(".lan")
            || match name.parse::<std::net::IpAddr>() {
                Ok(std::net::IpAddr::V4(ip)) => ip.is_loopback() || ip.is_private() || ip.is_link_local(),
                Ok(std::net::IpAddr::V6(ip)) => ip.is_loopback(),
                Err(_) => false,
            };
        format!("{}://{typed}", if local { "http" } else { "https" })
    };
    match reqwest::Url::parse(&url) {
        Ok(parsed) if parsed.host_str().is_some() => Ok(url),
        _ => Err(Error::Provider { provider: provider.into(), message: format!("not an address: {typed}") }),
    }
}

/// A server's host, with its port when it has one (`api.deepseek.com`, `10.0.0.2:8000`).
fn server_name(base_url: &str) -> Option<String> {
    let url = reqwest::Url::parse(base_url.trim()).ok()?;
    let host = url.host_str()?;
    Some(url.port().map_or_else(|| host.to_string(), |port| format!("{host}:{port}")))
}

/// Asks `model` a one-line question that needs a structured answer, as a run does: proves it answers (a local
/// runtime loads it if it hadn't).
pub async fn test_model(provider: &dyn LlmProvider, model: &str) -> Result<JsonResponse> {
    let request = JsonRequest {
        model: model.into(),
        system: "You answer in JSON.".into(),
        user: "Set ok to true.".into(),
        schema: serde_json::json!({
            "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": false,
        }),
        temperature: 0.0,
        max_output_tokens: 20,
        context_tokens: None,
        probabilities: false,
        images: vec![],
    };
    provider.complete_json(&request).await
}

/// The test pictures [`test_sight`] shows, first to last: what each is called, and its colour.
const TEST_PICTURES: [(&str, [u8; 3]); 2] = [("yellow", [255, 221, 0]), ("green", [0, 153, 68])];
/// What a model may call a test picture.
const COLOURS: [&str; 6] = ["black", "blue", "green", "red", "white", "yellow"];
/// Room for the sight test's answer, and for a model that thinks before it gives one.
const SIGHT_TEST_TOKENS: u32 = 400;

/// Shows `model` two test pictures, each one colour, and has it name them in order: proves that pictures sent with
/// a request arrive, several of them, in the order sent, which is what a describer's frames need. For a model whose
/// runtime can't say whether it reads pictures ([`LlmProvider::sees`]): a server that drops what its model can't
/// use, like a model that reads one picture a request, fails it as a model without sight does.
pub async fn test_sight(provider: &dyn LlmProvider, model: &str) -> Result<()> {
    #[derive(Deserialize)]
    struct Named {
        first: String,
        second: String,
    }
    let colour = serde_json::json!({ "type": "string", "enum": COLOURS });
    let request = JsonRequest {
        model: model.into(),
        system: "You answer in JSON.".into(),
        user: "Two pictures are shown, each filled with one colour. Name the colour of the first and of the second."
            .into(),
        schema: serde_json::json!({
            "type": "object", "properties": {"first": colour, "second": colour},
            "required": ["first", "second"], "additionalProperties": false,
        }),
        temperature: 0.0,
        max_output_tokens: SIGHT_TEST_TOKENS,
        context_tokens: None,
        probabilities: false,
        images: TEST_PICTURES.iter().map(|(_, rgb)| picture::flat(*rgb)).collect(),
    };
    let (named, _) = complete_as::<Named>(provider, &request).await?;
    let [(first, _), (second, _)] = TEST_PICTURES;
    let said = (named.first.trim().to_lowercase(), named.second.trim().to_lowercase());
    if (said.0.as_str(), said.1.as_str()) == (first, second) {
        return Ok(());
    }
    let message = format!(
        "{model} was shown a {first} and a {second} test picture and called them {} and {}: it doesn't read \
         pictures, or its server doesn't pass them on",
        said.0, said.1
    );
    Err(Error::Provider { provider: provider.config().name.clone(), message })
}

/// Whether `base_url` is on this machine.
pub(crate) fn is_loopback(base_url: &str) -> bool {
    reqwest::Url::parse(base_url.trim()).ok().and_then(|u| u.host_str().map(str::to_string)).is_some_and(|h| {
        h == "localhost" || h.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback()) || h == "[::1]"
    })
}

/// `OLLAMA_HOST` the way Ollama reads it ("host:port" or a URL), else the default local port.
fn ollama_base_url() -> String {
    match std::env::var("OLLAMA_HOST") {
        Ok(h) if !h.trim().is_empty() => {
            let h = h.trim().trim_end_matches('/');
            // Ollama listens on 0.0.0.0 when asked to; connect to it on loopback.
            let h = h.replace("0.0.0.0", "127.0.0.1");
            if h.contains("://") { h } else { format!("http://{h}") }
        }
        _ => "http://127.0.0.1:11434".into(),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    /// Bytes on disk for local models (lets the UI warn when it won't fit in VRAM).
    #[serde(default)]
    pub size_bytes: Option<u64>,
    #[serde(default)]
    pub context_tokens: Option<u32>,
    pub local: bool,
    /// Parameters and quantization, as a local runtime describes them (`9.0B`, `Q4_K_M`).
    #[serde(default)]
    pub parameters: Option<String>,
    #[serde(default)]
    pub quantization: Option<String>,
}

/// How a model install is going: the step (a runtime's own words for it), and how much of the part downloading now
/// is done (`completed` of `total` bytes) when that's known.
#[derive(Debug, Clone, PartialEq, Serialize, ts_rs::TS)]
#[ts(export)]
pub struct InstallProgress {
    pub status: String,
    pub completed: Option<u64>,
    pub total: Option<u64>,
}

/// A model a local runtime holds in memory right now.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct LoadedModel {
    pub id: String,
    /// Memory it takes in all.
    pub size_bytes: u64,
    /// The part of it in GPU memory.
    pub vram_bytes: u64,
    /// The context size it was loaded with.
    #[serde(default)]
    pub context_tokens: Option<u32>,
}

/// A model as `provider/model`, e.g. `ollama/qwen3.5:9b` (the model part may itself contain slashes).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct ModelRef {
    pub provider: String,
    pub model: String,
}

impl Default for ModelRef {
    /// Ollama, no model chosen yet.
    fn default() -> Self {
        Self { provider: "ollama".into(), model: String::new() }
    }
}

impl FromStr for ModelRef {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.split_once('/') {
            Some((provider, model)) if !provider.is_empty() && !model.is_empty() => {
                Ok(Self { provider: provider.into(), model: model.into() })
            }
            _ => Err(Error::Provider {
                provider: s.into(),
                message: "expected provider/model, e.g. ollama/qwen3.5:9b".into(),
            }),
        }
    }
}

impl std::fmt::Display for ModelRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.provider, self.model)
    }
}

/// One structured-output call: the reply must validate against `schema` (JSON Schema).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonRequest {
    pub model: String,
    pub system: String,
    pub user: String,
    pub schema: serde_json::Value,
    pub temperature: f32,
    pub max_output_tokens: u32,
    /// Context window to request from local runtimes. Ollama's default is small and it truncates silently,
    /// so the engine always sets this from the prompt size. Keep it the same for every call of a run:
    /// Ollama reloads the model whenever it changes.
    #[serde(default)]
    pub context_tokens: Option<u32>,
    /// Ask for the alternatives the model weighed at each token it wrote; a provider that can't gives none.
    #[serde(default)]
    pub probabilities: bool,
    /// Pictures shown with the user text (JPEG or PNG bytes), in order, before it: only for a model that reads them
    /// ([`LlmProvider::sees`], [`test_sight`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<Vec<u8>>,
}

impl JsonRequest {
    /// A context size that fits this prompt and the reply: a deliberately high token estimate (3 characters
    /// per token; transcripts with names and timestamps tokenize worse than prose), rounded up to 1024.
    pub fn context_needed(&self) -> u32 {
        context_for(self.system.len() + self.user.len(), self.max_output_tokens)
    }
}

/// See [`JsonRequest::context_needed`]; for sizing a whole run from its largest prompt.
pub fn context_for(prompt_chars: usize, max_output_tokens: u32) -> u32 {
    let tokens = prompt_chars as u32 / 3 + max_output_tokens + 256;
    tokens.div_ceil(1024).max(2) * 1024
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonResponse {
    pub value: serde_json::Value,
    pub input_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
    /// Times the request was sent again after a dropped connection, a timeout or a busy API.
    #[serde(default)]
    pub retries: u32,
    /// The tokens written, each with the alternatives weighed there, when the request asked and the provider can.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tokens: Vec<TokenChoice>,
}

/// A token the model wrote and the alternatives it weighed at that place, most likely first: (token,
/// log-probability), as they stood before sampling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenChoice {
    pub token: String,
    pub alternatives: Vec<(String, f32)>,
}

#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn config(&self) -> &ProviderConfig;
    async fn list_models(&self) -> Result<Vec<ModelInfo>>;
    async fn complete_json(&self, req: &JsonRequest) -> Result<JsonResponse>;
    /// What `model` can do besides writing text, as its runtime says, in its words ([`VISION`], `audio`,
    /// `thinking`, `tools`), asked for nothing: no request a user pays for, no model loaded. None: the runtime
    /// can't say.
    async fn capabilities(&self, _model: &str) -> Result<Option<Vec<String>>> {
        Ok(None)
    }
    /// Whether `model` reads pictures sent with a request ([`JsonRequest::images`]), as its runtime says
    /// ([`LlmProvider::capabilities`]). None: the runtime can't say (the model itself is asked, before a run shows
    /// it a frame: [`test_sight`]).
    async fn sees(&self, model: &str) -> Result<Option<bool>> {
        Ok(self.capabilities(model).await?.map(|can| can.iter().any(|c| c == VISION)))
    }
    /// The models the runtime has in memory now (runtimes that can't say report none).
    async fn loaded(&self) -> Result<Vec<LoadedModel>> {
        Ok(vec![])
    }
    /// Frees a model's memory now rather than when the runtime would time it out; `false` where that isn't
    /// possible.
    async fn release(&self, _model: &str) -> Result<bool> {
        Ok(false)
    }
    /// How many requests to have open at once: an API serves several; a local runtime runs one at a time.
    fn concurrency(&self) -> usize {
        1
    }
    /// Downloads `model` into the runtime, `progress` getting each step. Only Ollama can: LM Studio and llama.cpp
    /// manage their models themselves, and an API has none to download.
    async fn pull(
        &self,
        _model: &str,
        _progress: &(dyn Fn(InstallProgress) + Send + Sync),
        _cancel: &CancelToken,
    ) -> Result<()> {
        Err(Error::Invalid(format!("{} can't download models from VODStudio", self.config().name)))
    }
    /// Deletes `model` from the runtime; `false` when it wasn't there. Only Ollama can.
    async fn delete(&self, _model: &str) -> Result<bool> {
        Err(Error::Invalid(format!("{} can't delete models from VODStudio", self.config().name)))
    }
}

/// Calls the model and reads its reply as `T` (the typed mirror of `req.schema`). A reply that isn't JSON or
/// doesn't match is retried once, then reported; connection and API errors are returned as they are.
pub async fn complete_as<T: DeserializeOwned>(
    provider: &dyn LlmProvider,
    req: &JsonRequest,
) -> Result<(T, JsonResponse)> {
    complete_checked(provider, req, &|_: &T| Ok(())).await
}

/// The temperature a greedy request is sent again with after an invalid reply.
const RETRY_TEMPERATURE: f32 = 0.5;

/// [`complete_as`], with `check` turning a reply that parses but breaks a rule the schema states (a value
/// outside an enum, from a server that doesn't enforce schemas) into an invalid one, retried the same way.
pub async fn complete_checked<T: DeserializeOwned>(
    provider: &dyn LlmProvider,
    req: &JsonRequest,
    check: &(dyn Fn(&T) -> std::result::Result<(), String> + Sync),
) -> Result<(T, JsonResponse)> {
    let mut last = None;
    for attempt in 0..2 {
        // A greedy reply that came out invalid would come out the same again: the second attempt samples.
        let sampled;
        let req = if attempt == 1 && req.temperature == 0.0 {
            sampled = JsonRequest { temperature: RETRY_TEMPERATURE, ..req.clone() };
            &sampled
        } else {
            req
        };
        let err = match provider.complete_json(req).await {
            Ok(resp) => match T::deserialize(&resp.value) {
                Ok(v) => match check(&v) {
                    Ok(()) => return Ok((v, resp)),
                    Err(rule) => invalid_reply(&provider.config().name, rule),
                },
                Err(e) => invalid_reply(&provider.config().name, format!("{e} in {}", clip(&resp.value.to_string()))),
            },
            Err(e @ Error::InvalidReply { .. }) => e,
            Err(e) => return Err(e),
        };
        last = Some(err);
    }
    Err(last.expect("two attempts"))
}

fn invalid_reply(provider: &str, message: String) -> Error {
    Error::InvalidReply { provider: provider.into(), message }
}

/// Parses a model's text reply as JSON, tolerating a Markdown code fence around it.
fn parse_reply(provider: &str, text: &str) -> Result<serde_json::Value> {
    let t = text.trim();
    let t = t.strip_prefix("```json").or_else(|| t.strip_prefix("```")).map_or(t, |r| r.trim_end_matches("```")).trim();
    serde_json::from_str(t).map_err(|e| invalid_reply(provider, format!("not JSON ({e}): {}", clip(text))))
}

fn clip(s: &str) -> String {
    match s.char_indices().nth(300) {
        Some((i, _)) => format!("{}...", &s[..i]),
        None => s.to_string(),
    }
}

/// How many times a request is tried in all.
const ATTEMPTS: u32 = 4;
/// The wait before the first retry; it doubles after each.
#[cfg(not(test))]
const FIRST_WAIT: Duration = Duration::from_secs(1);
#[cfg(test)]
const FIRST_WAIT: Duration = Duration::from_millis(10);
/// The longest wait between tries, whatever `retry-after` asks.
const LONGEST_WAIT: Duration = Duration::from_secs(30);

/// Sends `req` under the request policy and returns the reply's body and how many retries it took. A remote API
/// gets 4 tries, waiting 1, 2, then 4 s (or what `retry-after` asks, up to 30 s), after a failed or dropped
/// connection, a timeout, 408, 409, 429 or a 5xx (529: overloaded). A local runtime is tried again only after a
/// dropped connection or a timeout: one that isn't running, or that fails a request (out of memory), fails the
/// same way again. Anything else is reported at once, as [`check`] words it.
async fn send(provider: &str, local: bool, req: reqwest::RequestBuilder) -> Result<(String, u32)> {
    let mut wait = FIRST_WAIT;
    for attempt in 0..ATTEMPTS {
        let last = attempt + 1 == ATTEMPTS;
        let this = req.try_clone().ok_or_else(|| Error::Provider {
            provider: provider.into(),
            message: "a request with a streamed body can't be sent again".into(),
        })?;
        let asked = match this.send().await {
            Ok(resp) if resp.status().is_success() => match resp.text().await {
                Ok(text) => return Ok((text, attempt)),
                Err(e) if last => return Err(failure(provider, Err(e)).await),
                Err(_) => None,
            },
            Ok(resp) => {
                if local || last || !matches!(resp.status().as_u16(), 408 | 409 | 429 | 500..=599) {
                    return Err(failure(provider, Ok(resp)).await);
                }
                let header = resp.headers().get("retry-after").and_then(|v| v.to_str().ok());
                header.and_then(|s| s.trim().parse::<f64>().ok()).filter(|s| s.is_finite() && *s >= 0.0)
            }
            Err(e) => {
                let dropped = e.is_timeout() || (e.is_request() && !e.is_connect()) || (!local && e.is_connect());
                if last || !dropped {
                    return Err(failure(provider, Err(e)).await);
                }
                None
            }
        };
        tokio::time::sleep(asked.map_or(wait, Duration::from_secs_f64).min(LONGEST_WAIT)).await;
        wait *= 2;
    }
    unreachable!("the last attempt returns")
}

/// [`check`]'s error for a failed request or an error status.
async fn failure(provider: &str, resp: std::result::Result<reqwest::Response, reqwest::Error>) -> Error {
    match check(provider, resp).await {
        Err(e) => e,
        Ok(r) => Error::Provider { provider: provider.into(), message: format!("unexpected {}", r.status()) },
    }
}

/// The HTTP client every adapter uses: a short connect timeout (a local runtime that isn't running fails
/// fast) and a long overall one (the first call loads the model).
fn http_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(600))
        .build()
        .map_err(|e| Error::Provider { provider: "http".into(), message: e.to_string() })
}

/// Turns a transport error or an error status into `Error::Provider` with the API's own message when it
/// sent one (`{"error": "..."}` or `{"error": {"message": "..."}}`).
async fn check(
    provider: &str,
    resp: std::result::Result<reqwest::Response, reqwest::Error>,
) -> Result<reqwest::Response> {
    let err = |message: String| Error::Provider { provider: provider.into(), message };
    let resp = resp.map_err(|e| {
        if e.is_connect() {
            err(format!("cannot connect ({}): is it running?", e.url().map_or("", |u| u.as_str())))
        } else if e.is_timeout() {
            err("timed out".into())
        } else {
            err(e.to_string())
        }
    })?;
    if resp.status().is_success() {
        return Ok(resp);
    }
    let status = resp.status();
    let body = resp.text().await.unwrap_or_default();
    let message = serde_json::from_str::<serde_json::Value>(&body)
        .ok()
        .and_then(|v| {
            let e = v.get("error")?;
            e.as_str().or_else(|| e.get("message")?.as_str()).map(str::to_string)
        })
        .unwrap_or_else(|| clip(body.trim()));
    Err(err(format!("{status}: {message}")))
}

#[cfg(test)]
pub(crate) mod mock {
    //! A local HTTP server standing in for a model runtime: every request body is recorded, replies come from
    //! a closure.

    use std::sync::{Arc, Mutex};

    use axum::http::{HeaderMap, StatusCode};
    use axum::response::IntoResponse;
    use serde_json::Value;

    pub type Reply = Box<dyn Fn(&str, &Value) -> (StatusCode, Value) + Send + Sync>;

    #[derive(Clone, Default)]
    pub struct Recorded(pub Arc<Mutex<Vec<(String, HeaderMap, Value)>>>);

    impl Recorded {
        pub fn bodies(&self, path: &str) -> Vec<Value> {
            self.0.lock().unwrap().iter().filter(|(p, _, _)| p == path).map(|(_, _, b)| b.clone()).collect()
        }

        pub fn headers(&self, path: &str) -> Vec<HeaderMap> {
            self.0.lock().unwrap().iter().filter(|(p, _, _)| p == path).map(|(_, h, _)| h.clone()).collect()
        }
    }

    /// Serves every path with `reply(path, body)` (a string reply goes as it is, other values as JSON); returns the
    /// base URL and the request log.
    pub async fn serve(reply: Reply) -> (String, Recorded) {
        let recorded = Recorded::default();
        let (log, reply) = (recorded.clone(), Arc::new(reply));
        let app = axum::Router::new().fallback(move |uri: axum::http::Uri, headers: HeaderMap, body: String| {
            let (log, reply) = (log.clone(), reply.clone());
            async move {
                let body: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
                let path = uri.path().to_string();
                log.0.lock().unwrap().push((path.clone(), headers, body.clone()));
                match reply(&path, &body) {
                    (status, Value::String(text)) => (status, text).into_response(),
                    (status, value) => (status, axum::Json(value)).into_response(),
                }
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (format!("http://{addr}"), recorded)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use axum::http::StatusCode;
    use serde_json::json;

    use super::*;

    #[test]
    fn model_refs() {
        let r: ModelRef = "ollama/hf.co/someone/model:Q4_K_M".parse().unwrap();
        assert_eq!((r.provider.as_str(), r.model.as_str()), ("ollama", "hf.co/someone/model:Q4_K_M"));
        assert_eq!(r.to_string(), "ollama/hf.co/someone/model:Q4_K_M");
        assert!("qwen3.5:9b".parse::<ModelRef>().is_err() && "ollama/".parse::<ModelRef>().is_err());
    }

    #[test]
    fn resolves_providers() {
        assert_eq!(ProviderConfig::resolve("lmstudio", None).unwrap().base_url, "http://127.0.0.1:1234/v1");
        let custom = ProviderConfig::resolve("myhost", Some(" http://10.0.0.2:8000/v1 ")).unwrap();
        assert_eq!(
            (custom.kind, custom.base_url.as_str(), custom.name.as_str()),
            (ProviderKind::OpenAiCompatible, "http://10.0.0.2:8000/v1", "10.0.0.2:8000")
        );
        // Each server elsewhere its own key, one on this machine none; a known API keeps its own wherever it is.
        let key = |id: &str, url: &str| ProviderConfig::resolve(id, Some(url)).unwrap().keychain_entry;
        assert_eq!(custom.keychain_entry.as_deref(), Some("server:10.0.0.2:8000"));
        assert_eq!(key("custom", "https://api.deepseek.com").as_deref(), Some("server:api.deepseek.com"));
        assert_eq!(key("custom", "http://127.0.0.1:8000/v1"), None);
        assert_eq!(key("openai", "https://example.org/v1").as_deref(), Some("openai"));
        let moved = ProviderConfig::resolve("ollama", Some("http://10.0.0.3:11434")).unwrap();
        assert_eq!((moved.kind, moved.base_url.as_str()), (ProviderKind::Ollama, "http://10.0.0.3:11434"));
        assert!(ProviderConfig::resolve("nope", None).is_err() && ProviderConfig::resolve("nope", Some(" ")).is_err());
    }

    #[test]
    fn an_address_as_typed() {
        let at = |id: &str, url: &str| ProviderConfig::resolve(id, Some(url)).unwrap();
        let deepseek = at("custom", "api.deepseek.com");
        assert_eq!(deepseek.base_url, "https://api.deepseek.com");
        assert_eq!(deepseek.keychain_entry.as_deref(), Some("server:api.deepseek.com"));
        assert_eq!(at("custom", "open.bigmodel.cn/api/paas/v4").base_url, "https://open.bigmodel.cn/api/paas/v4");
        // This machine and a local network: plain http, and a server on this machine takes no key.
        let local = at("custom", "localhost:8000/v1");
        assert_eq!((local.base_url.as_str(), local.keychain_entry), ("http://localhost:8000/v1", None));
        assert_eq!(at("ollama", "192.168.1.5:11434").base_url, "http://192.168.1.5:11434");
        assert_eq!(at("custom", "myserver:8000/v1").base_url, "http://myserver:8000/v1");
        assert_eq!(at("custom", " https://api.example.org/v1 ").base_url, "https://api.example.org/v1");
        let err = ProviderConfig::resolve("custom", Some("not an address")).unwrap_err().to_string();
        assert!(err.contains("not an address"), "{err}");
    }

    #[test]
    fn providers_described_once() {
        let list = providers();
        let ids: Vec<&str> = list.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, ["ollama", "lmstudio", "llamacpp", "anthropic", "openai", "gemini", OTHER_SERVER]);
        for p in &list[..list.len() - 1] {
            let config = ProviderConfig::builtin(&p.id).unwrap();
            assert_eq!(
                (p.name.as_str(), p.base_url.as_deref()),
                (config.name.as_str(), Some(config.base_url.as_str()))
            );
            assert_eq!(p.key, p.env_var.is_some(), "{}: a key, and where it can come from", p.id);
        }
        let installs: Vec<&str> = list.iter().filter(|p| p.installs).map(|p| p.id.as_str()).collect();
        assert_eq!(installs, ["ollama"]);
        assert!(list.last().unwrap().base_url.is_none() && ProviderConfig::builtin(OTHER_SERVER).is_none());
    }

    #[test]
    fn context_covers_prompt_and_reply() {
        assert_eq!(context_for(0, 0), 2048);
        assert_eq!(context_for(9000, 512), 4096); // 3000 + 512 + 256 = 3768
        assert_eq!(context_for(9300, 512), 4096);
        assert_eq!(context_for(10_200, 512), 5120); // 3400 + 512 + 256 = 4168
    }

    #[test]
    fn replies_in_code_fences_parse() {
        assert_eq!(parse_reply("p", "```json\n{\"a\": 1}\n```").unwrap(), json!({"a": 1}));
        assert_eq!(parse_reply("p", " {\"a\": 1} ").unwrap(), json!({"a": 1}));
        assert!(matches!(parse_reply("p", "Sure! Here it is"), Err(Error::InvalidReply { .. })));
    }

    #[derive(Debug, Deserialize)]
    struct Verdict {
        score: u8,
    }

    #[tokio::test]
    async fn invalid_replies_are_retried_once() {
        let calls = std::sync::Arc::new(AtomicU32::new(0));
        let n = calls.clone();
        // First reply misses the field, the second has it.
        let (base, log) = mock::serve(Box::new(move |_, _| {
            let content = if n.fetch_add(1, Ordering::SeqCst) == 0 { r#"{"scor": 4}"# } else { r#"{"score": 4}"# };
            (StatusCode::OK, json!({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}))
        }))
        .await;
        let cfg = ProviderConfig {
            name: "mock".into(),
            kind: ProviderKind::OpenAiCompatible,
            base_url: base,
            keychain_entry: None,
        };
        let p = cfg.connect(None).unwrap();
        let req = JsonRequest {
            model: "m".into(),
            system: "s".into(),
            user: "u".into(),
            schema: json!({}),
            temperature: 0.0,
            max_output_tokens: 64,
            context_tokens: None,
            probabilities: false,
            images: vec![],
        };
        let (v, _) = complete_as::<Verdict>(p.as_ref(), &req).await.unwrap();
        assert_eq!((v.score, calls.load(Ordering::SeqCst)), (4, 2));
        // The request was greedy: sent the same way it would fail the same way, so the second one samples.
        let temperatures: Vec<_> = log.bodies("/chat/completions").iter().map(|b| b["temperature"].clone()).collect();
        assert_eq!(temperatures, [json!(0.0), json!(0.5)]);
        let warm = JsonRequest { temperature: 0.2, ..req.clone() };
        calls.store(0, Ordering::SeqCst);
        complete_as::<Verdict>(p.as_ref(), &warm).await.unwrap();
        let temperatures: Vec<_> = log.bodies("/chat/completions").iter().map(|b| b["temperature"].clone()).collect();
        assert_eq!(temperatures[2..], [json!(0.2f32), json!(0.2f32)]);

        calls.store(0, Ordering::SeqCst);
        let always_bad = mock::serve(Box::new(|_, _| {
            (StatusCode::OK, json!({"choices": [{"message": {"content": "no"}, "finish_reason": "stop"}]}))
        }))
        .await;
        let cfg = ProviderConfig { base_url: always_bad.0, ..p.config().clone() };
        let err = complete_as::<Verdict>(cfg.connect(None).unwrap().as_ref(), &req).await.unwrap_err();
        assert!(matches!(err, Error::InvalidReply { .. }), "{err}");
        assert_eq!(always_bad.1.bodies("/chat/completions").len(), 2);
    }

    #[tokio::test]
    async fn a_model_proves_its_sight_by_naming_two_test_pictures() {
        let naming = |first: &'static str, second: &'static str| -> mock::Reply {
            Box::new(move |_, _| {
                let content = json!({"first": first, "second": second}).to_string();
                (StatusCode::OK, json!({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}))
            })
        };
        let at = |base_url: String| {
            let kind = ProviderKind::OpenAiCompatible;
            ProviderConfig { name: "mock".into(), kind, base_url, keychain_entry: None }.connect(None).unwrap()
        };
        let (base, log) = mock::serve(naming("Yellow", "green")).await;
        test_sight(at(base).as_ref(), "eyes").await.unwrap();
        // Two pictures, each a PNG, then the question.
        let content = &log.bodies("/chat/completions")[0]["messages"][1]["content"];
        assert_eq!(content.as_array().map(Vec::len), Some(3));
        assert!(content[1]["image_url"]["url"].as_str().unwrap().starts_with("data:image/png;base64,"));
        // Named in the wrong order, or guessed: a model without sight, or a server that drops pictures.
        for (first, second) in [("green", "yellow"), ("red", "blue")] {
            let (base, _) = mock::serve(naming(first, second)).await;
            let err = test_sight(at(base).as_ref(), "eyes").await.unwrap_err().to_string();
            assert!(err.contains(&format!("called them {first} and {second}")), "{err}");
            assert!(err.contains("doesn't read pictures"), "{err}");
        }
        // A server that refuses pictures says so itself.
        let refuses: mock::Reply =
            Box::new(|_, _| (StatusCode::BAD_REQUEST, json!({"error": {"message": "image input is not supported"}})));
        let (base, _) = mock::serve(refuses).await;
        let err = test_sight(at(base).as_ref(), "eyes").await.unwrap_err().to_string();
        assert!(err.contains("image input is not supported"), "{err}");
    }

    #[tokio::test]
    async fn api_errors_are_not_retried() {
        let (base, log) =
            mock::serve(Box::new(|_, _| (StatusCode::NOT_FOUND, json!({"error": {"message": "model 'm' not found"}}))))
                .await;
        let cfg = ProviderConfig {
            name: "mock".into(),
            kind: ProviderKind::OpenAiCompatible,
            base_url: base,
            keychain_entry: None,
        };
        let req = JsonRequest {
            model: "m".into(),
            system: String::new(),
            user: String::new(),
            schema: json!({}),
            temperature: 0.0,
            max_output_tokens: 8,
            context_tokens: None,
            probabilities: false,
            images: vec![],
        };
        let err = complete_as::<Verdict>(cfg.connect(None).unwrap().as_ref(), &req).await.unwrap_err();
        assert!(err.to_string().contains("404") && err.to_string().contains("model 'm' not found"), "{err}");
        assert_eq!(log.bodies("/chat/completions").len(), 1);
    }

    #[tokio::test]
    async fn a_runtime_that_is_not_running_fails_fast() {
        // Bind and drop to get a port nobody listens on.
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let cfg = ProviderConfig {
            name: "Ollama (local)".into(),
            kind: ProviderKind::Ollama,
            base_url: format!("http://127.0.0.1:{port}"),
            keychain_entry: None,
        };
        let err = cfg.connect(None).unwrap().list_models().await.unwrap_err();
        assert!(err.to_string().contains("is it running?"), "{err}");
    }
}
