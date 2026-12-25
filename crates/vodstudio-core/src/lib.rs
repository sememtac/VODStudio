//! VODStudio engine. Everything the app does lives here, headless, so the desktop UI, the CLI and the
//! agent-facing API are thin layers over the same code.
//!
//! Pipeline (see docs/ARCHITECTURE.md): probe -> extract audio -> transcribe -> signals -> select (a model
//! judges the transcript against the user's criteria) -> ground (quotes must exist in the transcript; times
//! come from word timings, never from the model) -> merge and rank -> trim -> export.

pub mod cancel;
pub mod catalog;
pub mod criteria;
pub mod error;
pub mod eval;
pub mod jobfile;
pub mod llm;
pub mod logging;
pub mod media;
pub mod models;
pub mod moments;
pub mod output;
pub mod pipeline;
pub mod profile;
pub mod resources;
pub mod select;
pub mod senses;
pub mod settings;
pub mod signals;
pub mod speech;
pub mod store;
pub mod timeline;
pub mod transcript;

#[cfg(test)]
mod testutil;

pub use error::{Error, Result};

/// Crate version, shown in the UI and returned by the API.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
