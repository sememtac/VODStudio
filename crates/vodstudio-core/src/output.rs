//! What the user asks for at the end of a run: from fully automatic to fully manual.

use serde::{Deserialize, Serialize};

use crate::timeline::{BumperSettings, TimelineFormat};
use crate::transcript::TranscriptFormat;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextFormat {
    Markdown,
    Csv,
    Json,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "tier")]
pub enum OutputRequest {
    /// Automatic: the top moments until `target_s` of airtime, in stream order, with bumpers between them.
    Montage { target_s: f64, format: TimelineFormat, bumper: BumperSettings, preview_render: bool },
    /// Semi-automatic: every ranked moment on one timeline, rank order, a gap between moments.
    Selects { format: TimelineFormat, gap_s: f64 },
    /// Rendered review clips, one file per moment, with handles.
    Clips { handles_s: f64 },
    /// Manual: a list of points of interest to read.
    Text { format: TextFormat },
    /// The full transcript.
    Transcript { format: TranscriptFormat },
}
