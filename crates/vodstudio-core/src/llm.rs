//! Model providers. Local models and frontier APIs sit behind one trait, so any model the user picks in the
//! app can do the selection work. Subscriptions (Claude Max, ChatGPT, ...) are not API keys: they plug in
//! through the agent API instead, with the user's own agent driving VODStudio (docs/ARCHITECTURE.md).

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::Result;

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
    /// Google Gemini native API.
    Gemini,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    /// Bytes on disk for local models (lets the UI warn when it won't fit in VRAM).
    #[serde(default)]
    pub size_bytes: Option<u64>,
    #[serde(default)]
    pub context_tokens: Option<u32>,
    pub local: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelRef {
    pub provider: String,
    pub model: String,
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
    /// so the engine always sets this from the prompt size.
    #[serde(default)]
    pub context_tokens: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonResponse {
    pub value: serde_json::Value,
    pub input_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
}

#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn config(&self) -> &ProviderConfig;
    async fn list_models(&self) -> Result<Vec<ModelInfo>>;
    async fn complete_json(&self, req: &JsonRequest) -> Result<JsonResponse>;
}
