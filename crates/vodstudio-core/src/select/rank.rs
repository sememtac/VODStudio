//! Ranking decides what reaches a montage. Weak and duplicate picks go; the rest are ordered highlights first,
//! then by the model's score, the signals the criteria weight and category balance.

use serde::{Deserialize, Serialize};

use super::Pick;
use crate::criteria::SignalWeights;
use crate::moments::Span;
use crate::signals::Loudness;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(default)]
pub struct RankOptions {
    /// Picks the model scored lower than this are dropped (3 = "mildly amusing" on the default scale); see
    /// [`passes`] for how a score makes the cut.
    pub min_score: u8,
    /// Of two picks whose payoffs are closer than this, only the better one stays (windows overlap, so the
    /// same moment is often picked twice).
    pub dedupe_s: f64,
}

impl Default for RankOptions {
    fn default() -> Self {
        Self { min_score: 3, dedupe_s: 25.0 }
    }
}

/// Whether a verdict makes the cut of `min_score`: its expected score rounds to the minimum or more (3.5 passes a
/// minimum of 4); the printed score decides when the provider gave no probabilities. The cut is lenient on
/// purpose: what passes is still ordered by the expected score, so the doubtful picks come last.
pub fn passes(printed: u8, expected: Option<f32>, min_score: u8) -> bool {
    match expected {
        Some(expected) => expected >= f32::from(min_score) - 0.5,
        None => printed >= min_score,
    }
}

/// A pick's grade for ordering: its expected score, else the printed one.
fn grade(p: &Pick) -> f32 {
    p.expected.unwrap_or(f32::from(p.score))
}

/// Drops picks below `min_score` or in category "none", orders the rest highlights first, then by score, then
/// weighted signals (loudness z around the payoff times its weight), then stream position; drops any pick whose
/// payoff is within `dedupe_s` of a better one (so a highlight wins over a pick for review); then, among picks
/// with the same score and the same whole-number signal, takes categories in turn (best of each category first),
/// so a montage isn't all one kind.
pub fn rank(
    mut picks: Vec<Pick>,
    opts: &RankOptions,
    weights: &SignalWeights,
    loudness: Option<&Loudness>,
) -> Vec<Pick> {
    picks.retain(|p| passes(p.score, p.expected, opts.min_score) && p.category != "none");
    let signal = |p: &Pick| match loudness {
        Some(l) if weights.loudness != 0.0 => {
            let around = Span { start: p.quote_span.end - 5.0, end: p.quote_span.end + 5.0 };
            weights.loudness * l.peak_z(around).max(0.0)
        }
        _ => 0.0,
    };
    let mut keyed: Vec<(f32, Pick)> = picks.into_iter().map(|p| (signal(&p), p)).collect();
    keyed.sort_by(|(sa, a), (sb, b)| {
        (b.highlight.cmp(&a.highlight))
            .then(grade(b).total_cmp(&grade(a)))
            .then(sb.total_cmp(sa))
            .then(a.quote_span.end.total_cmp(&b.quote_span.end))
    });

    let mut kept: Vec<(f32, Pick)> = Vec::new();
    for (s, p) in keyed {
        if kept.iter().all(|(_, k)| (k.quote_span.end - p.quote_span.end).abs() > opts.dedupe_s) {
            kept.push((s, p));
        }
    }

    let band = |(s, p): &(f32, Pick)| (p.highlight, grade(p).round() as i64, s.floor() as i64);
    let mut out = Vec::with_capacity(kept.len());
    let mut rest = kept.as_slice();
    while let Some(first) = rest.first() {
        let n = rest.iter().take_while(|x| band(x) == band(first)).count();
        out.extend(take_turns(&rest[..n]));
        rest = &rest[n..];
    }
    out
}

/// Interleaves categories: the best of each category (in order of their best pick), then the second best...
fn take_turns(items: &[(f32, Pick)]) -> Vec<Pick> {
    let mut groups: Vec<Vec<&Pick>> = Vec::new();
    for (_, p) in items {
        match groups.iter_mut().find(|g| g[0].category == p.category) {
            Some(g) => g.push(p),
            None => groups.push(vec![p]),
        }
    }
    let longest = groups.iter().map(Vec::len).max().unwrap_or(0);
    (0..longest).flat_map(|i| groups.iter().filter_map(move |g| g.get(i).map(|p| (*p).clone()))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signals::Envelope;

    fn pick(score: u8, category: &str, payoff_end: f64) -> Pick {
        Pick {
            window: 0.0,
            score,
            expected: None,
            doubt: None,
            category: category.into(),
            title: format!("{category} at {payoff_end}"),
            payoff_line: String::new(),
            quote: String::new(),
            quote_span: Span { start: payoff_end - 2.0, end: payoff_end },
            setup_at: None,
            setup: String::new(),
            ratio: 1.0,
            highlight: true,
        }
    }

    fn ends(picks: &[Pick]) -> Vec<f64> {
        picks.iter().map(|p| p.quote_span.end).collect()
    }

    #[test]
    fn drops_weak_and_filler_and_orders_by_score() {
        let picks =
            vec![pick(2, "funny", 100.0), pick(4, "none", 200.0), pick(3, "funny", 300.0), pick(5, "hype", 400.0)];
        assert_eq!(ends(&rank(picks, &RankOptions::default(), &SignalWeights::default(), None)), [400.0, 300.0]);
    }

    #[test]
    fn keeps_the_better_of_two_nearby_picks() {
        // Overlapping windows picked the same moment: 4 at 120 s and 3 at 130 s; 140 s is 20 s from the kept one.
        let picks =
            vec![pick(3, "funny", 130.0), pick(4, "funny", 120.0), pick(3, "funny", 146.0), pick(3, "funny", 140.0)];
        assert_eq!(ends(&rank(picks, &RankOptions::default(), &SignalWeights::default(), None)), [120.0, 146.0]);
    }

    #[test]
    fn takes_categories_in_turn_within_a_score() {
        let picks = vec![
            pick(4, "funny", 100.0),
            pick(4, "funny", 200.0),
            pick(4, "funny", 300.0),
            pick(4, "hype", 400.0),
            pick(4, "wholesome", 500.0),
            pick(5, "funny", 600.0),
        ];
        let ranked = rank(picks, &RankOptions::default(), &SignalWeights::default(), None);
        assert_eq!(ends(&ranked), [600.0, 100.0, 400.0, 500.0, 200.0, 300.0]);
    }

    #[test]
    fn highlights_come_first_and_win_overlaps() {
        let review = |score, end| Pick { highlight: false, ..pick(score, "scary", end) };
        // A pick for review scored 5 overlaps a highlight scored 3: the highlight stays, and leads.
        let picks = vec![review(5, 100.0), pick(3, "funny", 110.0), review(4, 300.0), pick(4, "hype", 500.0)];
        let ranked = rank(picks, &RankOptions::default(), &SignalWeights::default(), None);
        assert_eq!(ends(&ranked), [500.0, 110.0, 300.0]);
        assert_eq!(ranked.iter().map(|p| p.highlight).collect::<Vec<_>>(), [true, true, false]);
    }

    #[test]
    fn loudness_counts_only_when_weighted() {
        let mut db = vec![-40.0f32; 60_000];
        db[29_800..30_100].fill(-10.0); // loud at 298-301 s
        let loud = Envelope { db, start_s: 0.0 }.loudness();
        let picks = || vec![pick(4, "funny", 100.0), pick(4, "funny", 300.0)];
        let quiet = SignalWeights::default();
        assert_eq!(ends(&rank(picks(), &RankOptions::default(), &quiet, Some(&loud))), [100.0, 300.0]);
        let weighted = SignalWeights { loudness: 1.0 };
        assert_eq!(ends(&rank(picks(), &RankOptions::default(), &weighted, Some(&loud))), [300.0, 100.0]);
    }

    #[test]
    fn the_cut_rounds_the_expected_score() {
        // Whatever digit was printed, the probabilities decide where there are some.
        assert!(passes(1, Some(3.5), 4) && !passes(5, Some(3.4), 4));
        assert!(passes(1, Some(4.5), 5) && !passes(5, Some(4.49), 5));
        // None given: the printed score decides, as it always did.
        assert!(passes(4, None, 4) && !passes(3, None, 4));
    }

    #[test]
    fn the_expected_score_orders_picks() {
        let graded = |expected, end| Pick { expected, ..pick(5, "funny", end) };
        let picks = vec![graded(Some(3.2), 100.0), graded(None, 200.0), graded(Some(4.8), 300.0)];
        let ranked = rank(picks, &RankOptions::default(), &SignalWeights::default(), None);
        // Without probabilities a pick is graded by its printed score (5 here).
        assert_eq!(ranked.iter().map(|p| p.quote_span.end).collect::<Vec<_>>(), [200.0, 300.0, 100.0]);
    }
}
