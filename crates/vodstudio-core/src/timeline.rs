//! Timelines for editors. Clips reference the original VOD with in/out points (never pre-cut files), so the
//! editor can extend any cut. Markers carry each moment's rank, title and quote.

use std::io::Write;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimelineFormat {
    /// Final Cut Pro 7 XML (xmeml): DaVinci Resolve and Adobe Premiere Pro both import it.
    Fcp7Xml,
    /// FCPXML: Final Cut Pro (Resolve imports it too).
    Fcpxml,
    /// CMX 3600 EDL: the lowest common denominator (Avid, Vegas, most others; markers are limited).
    Edl,
    /// OpenTimelineIO.
    Otio,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TimelineItem {
    Clip { source: PathBuf, in_s: f64, out_s: f64, name: String },
    Bumper { source: PathBuf, length_s: f64 },
    Gap { length_s: f64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Marker {
    /// Timeline position in seconds.
    pub at_s: f64,
    pub name: String,
    pub comment: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Timeline {
    pub name: String,
    pub fps: f64,
    pub width: u32,
    pub height: u32,
    pub items: Vec<TimelineItem>,
    pub markers: Vec<Marker>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum BumperSource {
    /// Bits butt against each other (or sit a gap apart in a selects timeline).
    None,
    /// A user-supplied clip.
    File { path: PathBuf },
    /// Generated test card with a tone. The tone frequency is chosen so a whole number of cycles fits in one
    /// frame (e.g. 1020 Hz at 60 fps = 17 cycles), so trimming the bumper on any frame lands on a zero
    /// crossing and never clicks; audio is PCM because AAC's priming delay shifts the phase.
    Generated { style: String, tone_hz: Option<f64> },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BumperSettings {
    pub source: BumperSource,
    pub length_s: f64,
    /// Also put one before the first and after the last moment.
    pub at_ends: bool,
}

pub trait TimelineExporter {
    fn format(&self) -> TimelineFormat;
    fn file_extension(&self) -> &'static str;
    fn export(&self, timeline: &Timeline, out: &mut dyn Write) -> Result<()>;
}
