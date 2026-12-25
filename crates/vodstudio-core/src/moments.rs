//! Moments: what selection produces and every output tier consumes.

use serde::{Deserialize, Serialize};

use crate::llm::ModelRef;

/// A range of the VOD in seconds (file time).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct Span {
    pub start: f64,
    pub end: f64,
}

impl Span {
    pub fn len(&self) -> f64 {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }

    pub fn overlaps(&self, other: &Span, slack: f64) -> bool {
        self.start - slack <= other.end && self.end + slack >= other.start
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct Moment {
    /// Position in the ranked list (1 = best).
    pub rank: u32,
    pub title: String,
    /// A category id from the criteria.
    pub category: String,
    /// Usually one span; a setup and its payoff minutes apart are two spans played back to back.
    pub pieces: Vec<Span>,
    /// The payoff line as it appears in the transcript (grounded: the engine found it there).
    pub quote: String,
    /// Where the quote is, from the transcript's word timings.
    #[serde(default)]
    pub quote_span: Option<Span>,
    #[serde(default)]
    pub setup: String,
    #[serde(default)]
    pub payoff: String,
    /// The model's 1-5 score before ranking.
    pub score: u8,
    /// The score its probabilities add up to, when the provider gives them: finer than `score`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<f32>,
    /// Why a second look disagreed with this pick (a profile's `check`): it is then for review, not a highlight.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doubt: Option<String>,
    /// In a highlight category: ranked first and used for a montage. The others are for review.
    #[serde(default = "crate::criteria::yes")]
    pub highlight: bool,
    pub found_by: ModelRef,
    /// Set by the review screen.
    #[serde(default)]
    pub review: ReviewState,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum ReviewState {
    #[default]
    Unreviewed,
    Kept,
    Rejected,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_with_slack() {
        let a = Span { start: 10.0, end: 20.0 };
        assert!(a.overlaps(&Span { start: 20.0, end: 25.0 }, 0.0));
        assert!(!a.overlaps(&Span { start: 26.0, end: 30.0 }, 5.0));
        assert!(a.overlaps(&Span { start: 24.0, end: 30.0 }, 5.0));
    }
}
