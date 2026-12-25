//! The transcript as a model reads it: overlapping windows of `[h:mm:ss] line` text.

use std::fmt::Write as _;
use std::ops::Range;

use crate::moments::Span;
use crate::signals::Loudness;
use crate::transcript::{Segment, Transcript};

/// A line whose smoothed loudness z reaches this gets a leading `!`.
pub const LOUD_Z: f32 = 2.5;

#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    /// Segment start, seconds.
    pub t: f64,
    pub text: String,
    pub loud: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Window {
    pub start: f64,
    pub end: f64,
    /// The transcript segments it shows (contiguous; segments are in time order).
    pub segments: Range<usize>,
    pub lines: Vec<Line>,
}

impl Window {
    /// One `[h:mm:ss] line` per segment, `!` before loud lines (the format `criteria` describes to the model).
    pub fn render(&self) -> String {
        let mut out = String::new();
        for l in &self.lines {
            let _ = writeln!(out, "[{}] {}{}", stamp(l.t), if l.loud { "!" } else { "" }, l.text);
        }
        out
    }
}

/// `h:mm:ss`, rounded to the second.
pub fn stamp(t: f64) -> String {
    let s = t.max(0.0).round() as u64;
    format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

/// A timestamp as a model writes it back: `h:mm:ss`, `m:ss` or seconds, brackets and spaces around it
/// stripped. Only ever a hint for where to look: output times come from word timings.
pub fn parse_stamp(s: &str) -> Option<f64> {
    let s = s.trim_matches(|c: char| matches!(c, '[' | ']' | '(' | ')') || c.is_whitespace());
    let parts: Vec<&str> = s.split(':').collect();
    if s.is_empty() || parts.len() > 3 {
        return None;
    }
    let mut total = 0.0;
    for p in parts {
        total = total * 60.0 + p.trim().parse::<f64>().ok()?;
    }
    (total.is_finite() && total >= 0.0).then_some(total)
}

/// Windows `window_s` long every `hop_s`, from the first segment to the last. A window shows the segments
/// that start inside it; windows with fewer than 3 non-empty lines are skipped (nothing to judge).
pub fn windows(t: &Transcript, window_s: f64, hop_s: f64, loudness: Option<&Loudness>) -> Vec<Window> {
    let segs = &t.segments;
    let (Some(first), Some(last)) = (segs.first(), segs.last()) else { return vec![] };
    let mut out = vec![];
    let (mut w, mut lo) = (first.start, 0);
    while w < last.start {
        while lo < segs.len() && segs[lo].start < w {
            lo += 1;
        }
        let mut hi = lo;
        while hi < segs.len() && segs[hi].start < w + window_s {
            hi += 1;
        }
        let lines: Vec<Line> = segs[lo..hi].iter().filter_map(|s| line(s, loudness)).collect();
        if lines.len() >= 3 {
            out.push(Window { start: w, end: w + window_s, segments: lo..hi, lines });
        }
        w += hop_s;
    }
    out
}

/// The transcript's lines in order, as windows show them.
pub fn lines(t: &Transcript, loudness: Option<&Loudness>) -> Vec<Line> {
    t.segments.iter().filter_map(|s| line(s, loudness)).collect()
}

/// A segment as a line to read: its text on one line, marked when it's loud; `None` when it has no text.
fn line(s: &Segment, loudness: Option<&Loudness>) -> Option<Line> {
    let text = s.text.split_whitespace().collect::<Vec<_>>().join(" ");
    let loud = loudness.is_some_and(|l| l.peak_z(Span { start: s.start, end: s.end.max(s.start + 0.5) }) >= LOUD_Z);
    (!text.is_empty()).then_some(Line { t: s.start, text, loud })
}

/// Chunks of about `tokens` tokens of transcript (3 characters a token, the estimate context sizing uses), in
/// order, each starting `overlap_s` before the one before it ended, so a moment at a cut is read whole in one of
/// them. Chunks with fewer than 3 non-empty lines are skipped, as windows are.
pub fn chunks(t: &Transcript, tokens: u32, overlap_s: f64, loudness: Option<&Loudness>) -> Vec<Window> {
    let segs = &t.segments;
    // A line's room: its text and its `[h:mm:ss] ` stamp.
    let size = |s: &Segment| s.text.len() + 12;
    let budget = tokens as usize * 3;
    let (mut out, mut lo) = (vec![], 0);
    while lo < segs.len() {
        let (mut hi, mut used) = (lo + 1, size(&segs[lo]));
        while hi < segs.len() && used + size(&segs[hi]) <= budget {
            used += size(&segs[hi]);
            hi += 1;
        }
        let lines: Vec<Line> = segs[lo..hi].iter().filter_map(|s| line(s, loudness)).collect();
        if lines.len() >= 3 {
            out.push(Window { start: segs[lo].start, end: segs[hi - 1].end, segments: lo..hi, lines });
        }
        if hi == segs.len() {
            break;
        }
        let from = segs[hi - 1].end - overlap_s;
        lo = (lo + 1..hi).find(|&i| segs[i].start >= from).unwrap_or(hi);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signals::Envelope;
    use crate::transcript::Segment;

    pub(crate) fn transcript(lines: &[(f64, &str)]) -> Transcript {
        let segments = lines
            .iter()
            .map(|&(start, text)| Segment { start, end: start + 2.0, text: text.into(), words: vec![], speaker: None })
            .collect();
        Transcript { model: "test".into(), language: None, segments, ..Default::default() }
    }

    #[test]
    fn slices_overlapping_windows() {
        let lines: Vec<(f64, String)> = (0..30).map(|i| (10.0 * i as f64 + 5.0, format!("line {i}"))).collect();
        let t = transcript(&lines.iter().map(|(s, l)| (*s, l.as_str())).collect::<Vec<_>>());
        let ws = windows(&t, 120.0, 60.0, None);
        let starts: Vec<f64> = ws.iter().map(|w| w.start).collect();
        assert_eq!(starts, [5.0, 65.0, 125.0, 185.0, 245.0]);
        assert_eq!(ws[0].segments, 0..12);
        assert_eq!(ws[1].segments, 6..18);
        assert_eq!(ws[4].segments, 24..30);
        assert!(ws[0].render().starts_with("[0:00:05] line 0\n[0:00:15] line 1\n"));
    }

    #[test]
    fn skips_sparse_windows_and_empty_lines() {
        let t = transcript(&[(0.0, "a"), (1.0, "  "), (2.0, "b"), (500.0, "c"), (501.0, "d"), (502.0, "e")]);
        let starts: Vec<f64> = windows(&t, 120.0, 60.0, None).iter().map(|w| w.start).collect();
        // The window at 0 s has two real lines; the ones at 420 and 480 s show the last three.
        assert_eq!(starts, [420.0, 480.0]);
    }

    #[test]
    fn marks_loud_lines() {
        // Talk at -40 dB with ±2 dB variation, a 3 s shout at 60 s.
        let mut db: Vec<f32> = (0..12_000).map(|i| -40.0 + 2.0 * ((i / 50) % 3) as f32 - 2.0).collect();
        db[6000..6300].fill(-15.0);
        let loud = Envelope { db, start_s: 0.0 }.loudness();
        let t = transcript(&[(20.0, "calm"), (40.0, "still calm"), (60.5, "WHAT"), (80.0, "okay")]);
        let text = windows(&t, 120.0, 60.0, Some(&loud))[0].render();
        assert_eq!(text, "[0:00:20] calm\n[0:00:40] still calm\n[0:01:01] !WHAT\n[0:01:20] okay\n");
    }

    #[test]
    fn parses_model_timestamps() {
        assert_eq!(parse_stamp("[1:02:03]"), Some(3723.0));
        assert_eq!(parse_stamp(" 2:03 "), Some(123.0));
        assert_eq!(parse_stamp("(0:00:07.5)"), Some(7.5));
        assert_eq!(parse_stamp("soon"), None);
        assert_eq!(parse_stamp(""), None);
        assert_eq!(stamp(3722.6), "1:02:03");
    }
}
