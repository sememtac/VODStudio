use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The message leaves the cause to `source()`, which `{:#}` (anyhow) and the API print after it.
    #[error("cannot access {path}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("cannot parse {path}: {message}")]
    Parse { path: PathBuf, message: String },
    /// A profile or settings file that can't be used (see `store`); the message says which.
    #[error("{0}")]
    Stored(String),
    #[error("{tool}: {message}")]
    Tool { tool: String, message: String },
    #[error("model provider {provider}: {message}")]
    Provider { provider: String, message: String },
    /// The model answered, but not with JSON matching the requested schema (retried once before this).
    #[error("model provider {provider}: invalid reply: {message}")]
    InvalidReply { provider: String, message: String },
    /// The user stopped the job; finished stages stay in the work folder.
    #[error("cancelled")]
    Cancelled,
    /// A request that can't be run as asked (a segment outside the VOD, ...).
    #[error("{0}")]
    Invalid(String),
    #[error("not implemented yet: {0}")]
    NotImplemented(&'static str),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, Error>;
