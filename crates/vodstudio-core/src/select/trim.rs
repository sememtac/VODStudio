//! Trimming: cut points from the grounded quote's word timings, moved into the quietest 10 ms nearby (so a
//! cut lands between syllables) and onto the VOD's frames.

use serde::{Deserialize, Serialize};

use crate::media::FrameRate;
use crate::moments::Span;
use crate::signals::Envelope;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(default)]
pub struct TrimRules {
    /// Kept before the quote's first word at least (the cut starts earlier where the judge's setup line does).
    pub lead_in_s: f64,
    /// Kept after the quote's last word: the beat after the payoff.
    pub tail_s: f64,
    /// How far an in point may move (earlier, later) to land in a gap: mostly earlier, never into the first word.
    pub snap_in_s: (f64, f64),
    /// The same for an out point: mostly later, never into the last word.
    pub snap_out_s: (f64, f64),
}

impl Default for TrimRules {
    fn default() -> Self {
        Self { lead_in_s: 6.0, tail_s: 0.3, snap_in_s: (0.25, 0.05), snap_out_s: (0.05, 0.25) }
    }
}

/// How long a moment may be: the criteria's shortest and longest moment, the range the model is told.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lengths {
    pub min_s: f64,
    pub max_s: f64,
}

/// The cut for a quote: out = last word + `tail_s`; in = `lead_in_s` before the first word, or where the judge's
/// setup line starts (`setup`) when that is earlier, but no more than `lengths.max_s` before the out point (a long
/// setup or quote loses its beginning); at least `lengths.min_s` long; kept inside `bounds` (the media, or the
/// segment a run covers; an end of 0 = unknown), snapped with `envelope`, quantised to `frame_rate`.
pub fn trim(
    quote: Span,
    setup: Option<f64>,
    rules: &TrimRules,
    lengths: Lengths,
    envelope: Option<&Envelope>,
    frame_rate: Option<FrameRate>,
    bounds: Span,
) -> Span {
    let start_limit = bounds.start.max(0.0);
    let end_limit = if bounds.end > 0.0 { bounds.end } else { f64::INFINITY };
    let mut out = (quote.end + rules.tail_s).min(end_limit);
    let lead_in = quote.start - rules.lead_in_s;
    let wanted = setup.map_or(lead_in, |s| s.min(lead_in));
    let mut cut_in = (out - lengths.max_s).max(wanted).max(start_limit);
    if out - cut_in < lengths.min_s {
        out = (cut_in + lengths.min_s).min(end_limit);
        cut_in = (out - lengths.min_s).max(start_limit);
    }
    if let Some(env) = envelope {
        cut_in = env.quietest(cut_in, rules.snap_in_s.0, rules.snap_in_s.1);
        out = env.quietest(out, rules.snap_out_s.0, rules.snap_out_s.1);
    }
    if let Some(rate) = frame_rate {
        cut_in = rate.quantise(cut_in);
        out = rate.quantise(out);
        if cut_in < start_limit {
            cut_in = rate.seconds_at((start_limit * rate.fps()).ceil() as i64);
        }
        if out > end_limit {
            out = rate.seconds_at((end_limit * rate.fps()).floor() as i64);
        }
    }
    Span { start: cut_in.max(start_limit), end: out.min(end_limit) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_stay_inside_a_segment() {
        // A quote 2 s into a segment starting at 3600 s: the 6-s lead-in stops at the segment's start.
        let bounds = Span { start: 3600.0, end: 3700.0 };
        let cut =
            trim(Span { start: 3602.0, end: 3604.0 }, None, &TrimRules::default(), LENGTHS, None, Some(SIXTY), bounds);
        assert_eq!(cut.start, 3600.0);
        assert!(cut.end <= 3700.0 && cut.len() >= 6.0, "{cut:?}");
    }

    const SIXTY: FrameRate = FrameRate { num: 60, den: 1 };
    /// The longest moment and the shortest as the cut had them before they were the criteria's.
    const LENGTHS: Lengths = Lengths { min_s: 6.0, max_s: 25.0 };

    fn frame_aligned(t: f64) -> bool {
        ((t * 60.0) - (t * 60.0).round()).abs() < 1e-6
    }

    #[test]
    fn leads_in_and_tails_out() {
        let cut = trim(
            Span { start: 100.0, end: 103.0 },
            None,
            &TrimRules::default(),
            LENGTHS,
            None,
            None,
            Span { start: 0.0, end: 0.0 },
        );
        assert_eq!(cut, Span { start: 94.0, end: 103.3 });
    }

    #[test]
    fn the_setup_line_starts_the_cut() {
        let (quote, unbounded) = (Span { start: 100.0, end: 103.0 }, Span { start: 0.0, end: 0.0 });
        let cut = |setup| trim(quote, Some(setup), &TrimRules::default(), LENGTHS, None, None, unbounded);
        // A setup 20 s before the payoff: the cut starts there, not 6 s before the payoff.
        assert_eq!(cut(80.0), Span { start: 80.0, end: 103.3 });
        // One further back than the longest moment allows: held to it.
        assert!((cut(40.0).start - 78.3).abs() < 1e-9 && (cut(40.0).end - 103.3).abs() < 1e-9, "{:?}", cut(40.0));
        // One inside the lead-in changes nothing.
        assert_eq!(cut(97.0), Span { start: 94.0, end: 103.3 });
    }

    #[test]
    fn long_quotes_lose_their_beginning() {
        let cut = trim(
            Span { start: 100.0, end: 140.0 },
            None,
            &TrimRules::default(),
            LENGTHS,
            None,
            None,
            Span { start: 0.0, end: 0.0 },
        );
        assert!((cut.start - 115.3).abs() < 1e-9 && (cut.end - 140.3).abs() < 1e-9);
    }

    #[test]
    fn stays_inside_the_media_and_long_enough() {
        let cut = trim(
            Span { start: 1.0, end: 1.5 },
            None,
            &TrimRules::default(),
            LENGTHS,
            None,
            None,
            Span { start: 0.0, end: 0.0 },
        );
        assert_eq!(cut, Span { start: 0.0, end: 6.0 });
        let cut = trim(
            Span { start: 98.0, end: 99.9 },
            None,
            &TrimRules::default(),
            LENGTHS,
            None,
            Some(SIXTY),
            Span { start: 0.0, end: 100.0 },
        );
        assert!(cut.end <= 100.0 && cut.len() >= 6.0, "{cut:?}");
    }

    #[test]
    fn snaps_into_gaps_then_onto_frames() {
        let mut db = vec![-20.0f32; 20_000];
        db[9_380] = -70.0; // 93.80 s: 0.2 s before the planned in point
        db[10_345] = -70.0; // 103.45 s: 0.15 s after the planned out point
        let env = Envelope { db, start_s: 0.0 };
        let cut = trim(
            Span { start: 100.0, end: 103.0 },
            None,
            &TrimRules::default(),
            LENGTHS,
            Some(&env),
            Some(SIXTY),
            Span { start: 0.0, end: 0.0 },
        );
        assert!((cut.start - 93.8).abs() < 1.0 / 120.0 && (cut.end - 103.45).abs() < 1.0 / 120.0, "{cut:?}");
        assert!(frame_aligned(cut.start) && frame_aligned(cut.end));
        assert!(cut.len() >= 6.0 && cut.len() <= 25.5);
    }
}
