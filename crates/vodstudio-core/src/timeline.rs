//! Timelines for editors. Clips reference the original VOD with in/out points (never pre-cut files), so the
//! editor can extend any cut. Markers carry each moment's rank, title and quote.

mod fcp7;

use std::io::Write;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

pub use fcp7::Fcp7Xml;

use crate::media::{FrameRate, MediaInfo};
use crate::moments::Moment;
use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum TimelineItem {
    /// A stretch of a source; `source` indexes `Timeline::sources`.
    Clip {
        source: usize,
        in_s: f64,
        out_s: f64,
        name: String,
    },
    Gap {
        length_s: f64,
    },
}

impl TimelineItem {
    pub fn length_s(&self) -> f64 {
        match self {
            Self::Clip { in_s, out_s, .. } => out_s - in_s,
            Self::Gap { length_s } => *length_s,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Marker {
    /// Timeline position in seconds.
    pub at_s: f64,
    pub name: String,
    pub comment: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Timeline {
    pub name: String,
    /// The sequence's rate: the VOD's.
    pub frame_rate: FrameRate,
    pub width: u32,
    pub height: u32,
    /// The media the clips play from (probed).
    pub sources: Vec<MediaInfo>,
    pub items: Vec<TimelineItem>,
    pub markers: Vec<Marker>,
}

/// A clip between montage moments, at most `length_s` of it (0 = all of it).
#[derive(Debug, Clone, Copy)]
pub struct Bumper<'a> {
    pub media: &'a MediaInfo,
    pub length_s: f64,
    /// Also one before the first and after the last moment.
    pub at_ends: bool,
}

impl Timeline {
    fn empty(name: &str, vod: &MediaInfo) -> Result<Self> {
        let video = vod.video.as_ref().ok_or_else(|| Error::Tool {
            tool: "timeline".into(),
            message: format!("{} has no video stream", vod.path.display()),
        })?;
        Ok(Self {
            name: name.into(),
            frame_rate: video.frame_rate,
            width: video.width,
            height: video.height,
            sources: vec![vod.clone()],
            items: vec![],
            markers: vec![],
        })
    }

    pub fn duration_s(&self) -> f64 {
        self.items.iter().map(TimelineItem::length_s).sum()
    }

    /// Plays a moment's pieces back to back (from source 0, the VOD), with a marker at its start (`star`: a ★
    /// before its name).
    fn push_moment(&mut self, m: &Moment, star: bool) {
        let at_s = self.duration_s();
        let star = if star { "★ " } else { "" };
        self.markers.push(Marker { at_s, name: format!("{star}#{} {}", m.rank, m.title), comment: m.quote.clone() });
        let n = m.pieces.len();
        for (k, p) in m.pieces.iter().enumerate() {
            let part = if n > 1 { format!(" ({}/{n})", k + 1) } else { String::new() };
            let name = format!("#{} {}{part}", m.rank, m.title);
            self.items.push(TimelineItem::Clip { source: 0, in_s: p.start, out_s: p.end, name });
        }
    }

    /// Selects: every moment in rank order (highlights first, then the ones for review) with `gap_s` between
    /// moments, a marker on each (rank and title, the quote as the comment; highlights starred when there are
    /// moments for review too). The pool an editor builds the edit from.
    pub fn selects(name: &str, vod: &MediaInfo, moments: &[Moment], gap_s: f64) -> Result<Self> {
        let mut t = Self::empty(name, vod)?;
        let mut ranked: Vec<&Moment> = moments.iter().collect();
        ranked.sort_by_key(|m| m.rank);
        let mixed = moments.iter().any(|m| !m.highlight);
        for (i, m) in ranked.into_iter().enumerate() {
            if i > 0 && gap_s > 0.0 {
                t.items.push(TimelineItem::Gap { length_s: gap_s });
            }
            t.push_moment(m, mixed && m.highlight);
        }
        Ok(t)
    }

    /// Montage: the best of `moments` (the pipeline passes the highlights), by rank, until moments plus bumpers
    /// reach `target_s` (the last one may run over), then played in stream order with the bumper between them.
    pub fn montage(
        name: &str,
        vod: &MediaInfo,
        moments: &[Moment],
        target_s: f64,
        bumper: Option<Bumper<'_>>,
    ) -> Result<Self> {
        let mut t = Self::empty(name, vod)?;
        let bumper_len =
            bumper.map(|b| if b.length_s > 0.0 { b.length_s.min(b.media.duration_s) } else { b.media.duration_s });
        let mut ranked: Vec<&Moment> = moments.iter().collect();
        ranked.sort_by_key(|m| m.rank);
        let (mut picked, mut airtime) = (Vec::new(), 0.0);
        for m in ranked {
            if airtime >= target_s {
                break;
            }
            let between = if picked.is_empty() { 0.0 } else { bumper_len.unwrap_or(0.0) };
            airtime += m.pieces.iter().map(|p| p.len()).sum::<f64>() + between;
            picked.push(m);
        }
        picked.sort_by(|a, b| a.pieces[0].start.total_cmp(&b.pieces[0].start));
        if let (Some(b), Some(len)) = (bumper, bumper_len) {
            t.sources.push(b.media.clone());
            let clip = || TimelineItem::Clip { source: 1, in_s: 0.0, out_s: len, name: "bumper".into() };
            let ends = b.at_ends && !picked.is_empty();
            for (i, m) in picked.iter().enumerate() {
                if i > 0 || ends {
                    t.items.push(clip());
                }
                t.push_moment(m, false);
            }
            if ends {
                t.items.push(clip());
            }
        } else {
            for m in picked {
                t.push_moment(m, false);
            }
        }
        Ok(t)
    }
}

pub trait TimelineExporter {
    fn format(&self) -> TimelineFormat;
    fn file_extension(&self) -> &'static str;
    fn export(&self, timeline: &Timeline, out: &mut dyn Write) -> Result<()>;
}

#[derive(Debug, Clone, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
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

#[derive(Debug, Clone, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct BumperSettings {
    pub source: BumperSource,
    /// Seconds of the bumper to use (0 = all of it).
    pub length_s: f64,
    /// Also put one before the first and after the last moment.
    pub at_ends: bool,
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::Path;

    use super::*;
    use crate::llm::ModelRef;
    use crate::media::VideoInfo;
    use crate::moments::{ReviewState, Span};

    pub fn vod(path: &str, duration_s: f64) -> MediaInfo {
        MediaInfo {
            path: Path::new(path).into(),
            duration_s,
            video: Some(VideoInfo {
                codec: "h264".into(),
                width: 1920,
                height: 1080,
                frame_rate: FrameRate { num: 60, den: 1 },
                start_s: 0.0,
            }),
            audio: Some(crate::media::AudioInfo { codec: "aac".into(), sample_rate: 48000, channels: 2, start_s: 0.0 }),
            audio_streams: 1,
        }
    }

    pub fn moment(rank: u32, pieces: &[(f64, f64)]) -> Moment {
        Moment {
            rank,
            title: format!("Moment {rank}"),
            highlight: true,
            category: "funny".into(),
            pieces: pieces.iter().map(|&(start, end)| Span { start, end }).collect(),
            quote: format!("quote {rank} & <more>"),
            quote_span: None,
            setup: String::new(),
            payoff: String::new(),
            score: 4,
            found_by: ModelRef { provider: "ollama".into(), model: "m".into() },
            review: ReviewState::Unreviewed,
        }
    }

    fn clips(t: &Timeline) -> Vec<(usize, f64, f64)> {
        t.items
            .iter()
            .filter_map(|i| match i {
                TimelineItem::Clip { source, in_s, out_s, .. } => Some((*source, *in_s, *out_s)),
                TimelineItem::Gap { .. } => None,
            })
            .collect()
    }

    #[test]
    fn selects_in_rank_order_with_gaps_and_markers() {
        let moments =
            [moment(2, &[(500.0, 510.0)]), moment(1, &[(100.0, 108.0)]), moment(3, &[(50.0, 56.0), (900.0, 904.0)])];
        let t = Timeline::selects("s", &vod("v.mp4", 1000.0), &moments, 1.0).unwrap();
        assert_eq!(clips(&t), [(0, 100.0, 108.0), (0, 500.0, 510.0), (0, 50.0, 56.0), (0, 900.0, 904.0)]);
        assert_eq!(t.items.iter().filter(|i| matches!(i, TimelineItem::Gap { .. })).count(), 2);
        let at: Vec<f64> = t.markers.iter().map(|m| m.at_s).collect();
        assert_eq!(at, [0.0, 9.0, 20.0]);
        assert_eq!(t.markers[0].name, "#1 Moment 1");
        assert_eq!(t.duration_s(), 8.0 + 1.0 + 10.0 + 1.0 + 10.0);

        // With moments for review among them, the highlights are starred.
        let mut review = moments.clone();
        review[2].highlight = false;
        let t = Timeline::selects("s", &vod("v.mp4", 1000.0), &review, 1.0).unwrap();
        let names: Vec<&str> = t.markers.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["★ #1 Moment 1", "★ #2 Moment 2", "#3 Moment 3"]);
    }

    #[test]
    fn montage_fills_the_airtime_by_rank_and_plays_in_stream_order() {
        // 10 s moments; target 25 s with a 1 s bumper: ranks 1-3 (10 + 11 + 11 = 32 >= 25).
        let moments: Vec<Moment> =
            (1..=5).map(|r| moment(r, &[(1000.0 - 100.0 * r as f64, 1010.0 - 100.0 * r as f64)])).collect();
        let bumper = vod("bumper.mov", 1.0);
        let b = Bumper { media: &bumper, length_s: 0.0, at_ends: false };
        let t = Timeline::montage("m", &vod("v.mp4", 2000.0), &moments, 25.0, Some(b)).unwrap();
        assert_eq!(clips(&t), [(0, 700.0, 710.0), (1, 0.0, 1.0), (0, 800.0, 810.0), (1, 0.0, 1.0), (0, 900.0, 910.0)]);
        assert_eq!(t.sources.len(), 2);
        let with_ends =
            Timeline::montage("m", &vod("v.mp4", 2000.0), &moments, 25.0, Some(Bumper { at_ends: true, ..b })).unwrap();
        assert_eq!(clips(&with_ends).len(), 7);
        let plain = Timeline::montage("m", &vod("v.mp4", 2000.0), &moments, 25.0, None).unwrap();
        assert_eq!(clips(&plain).len(), 3, "10 + 10 + 10 >= 25 without bumpers");
    }
}
