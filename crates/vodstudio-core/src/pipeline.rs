//! Jobs: one VOD through the pipeline. Every stage writes its artifacts to the VOD's project folder, so a
//! job resumes after a crash, a cancel or a closed laptop, and the agent API can run single stages.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::criteria::Criteria;
use crate::llm::ModelRef;
use crate::output::OutputRequest;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Probe,
    ExtractAudio,
    Transcribe,
    Signals,
    Select,
    Ground,
    Rank,
    Trim,
    Export,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum SelectionStrategy {
    /// The model judges short overlapping windows; works with small local models and gives tight cuts.
    WindowJudge { window_s: f64, hop_s: f64, picks_per_window: u32 },
    /// The model reads long chunks and returns a shortlist; needs a large context window.
    ChunkReader { chunk_tokens: u32, overlap_s: f64 },
}

impl Default for SelectionStrategy {
    fn default() -> Self {
        Self::WindowJudge { window_s: 120.0, hop_s: 60.0, picks_per_window: 1 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub vod: PathBuf,
    pub criteria: Criteria,
    pub strategy: SelectionStrategy,
    pub model: ModelRef,
    pub outputs: Vec<OutputRequest>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "event")]
pub enum JobEvent {
    StageStarted { stage: Stage },
    Progress { stage: Stage, fraction: f32 },
    StageFinished { stage: Stage },
    Failed { stage: Stage, message: String },
    Done,
}
