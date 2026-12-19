//! Scoring moments against a reference: the moments a person picked by hand (or published) for the same VOD.
//! Lenient: one of a moment's cuts, widened by 5 s, overlaps a reference span. Pointed: the moment's quote is
//! within 15 s of a reference span (the model found the line, not just the neighbourhood).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::moments::{Moment, Span};
use crate::select::WordIndex;
use crate::transcript::Transcript;
use crate::{Error, Result};

/// A reference moment: one or more spans of the VOD (seconds) and an optional label for reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceMoment {
    #[serde(default)]
    pub label: String,
    pub spans: Vec<Span>,
}

/// Reads a reference file: a JSON array of `{"label": ..., "start": s, "end": s}` or
/// `{"label": ..., "spans": [{"start": s, "end": s}, ...]}` (label optional).
pub fn load_reference(path: &Path) -> Result<Vec<ReferenceMoment>> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Entry {
        Spans {
            #[serde(default)]
            label: String,
            spans: Vec<Span>,
        },
        One {
            #[serde(default)]
            label: String,
            start: f64,
            end: f64,
        },
    }
    let text = std::fs::read_to_string(path).map_err(|source| Error::Io { path: path.into(), source })?;
    let entries: Vec<Entry> =
        serde_json::from_str(&text).map_err(|e| Error::Parse { path: path.into(), message: e.to_string() })?;
    Ok(entries
        .into_iter()
        .enumerate()
        .map(|(i, e)| {
            let (label, spans) = match e {
                Entry::Spans { label, spans } => (label, spans),
                Entry::One { label, start, end } => (label, vec![Span { start, end }]),
            };
            ReferenceMoment { label: if label.is_empty() { format!("#{}", i + 1) } else { label }, spans }
        })
        .collect())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalOptions {
    /// A cut this close to a reference span counts as overlapping it (lenient).
    pub lenient_slack_s: f64,
    /// A quote this close to a reference span counts as pointing at it (pointed).
    pub pointed_slack_s: f64,
    /// Also score the montage this long (top moments until the airtime, bumpers included).
    pub montage_s: Option<f64>,
    pub bumper_s: f64,
    /// Report hits within the top N moments for each N.
    pub tops: Vec<usize>,
}

impl Default for EvalOptions {
    fn default() -> Self {
        Self { lenient_slack_s: 5.0, pointed_slack_s: 15.0, montage_s: None, bumper_s: 0.0, tops: vec![10, 20, 50] }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hits {
    /// How many moments were scored.
    pub moments: usize,
    pub lenient: usize,
    pub pointed: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    pub reference: usize,
    pub all: Hits,
    /// Hits within the top N (as ranked).
    pub top: Vec<Hits>,
    pub montage: Option<Hits>,
    /// Moments whose cuts overlap no reference moment at all (lenient).
    pub unmatched_moments: usize,
    /// Moments whose quote could be placed (grounded, or found in the transcript).
    pub quotes_located: usize,
    pub median_length_s: f64,
    /// Reference moments no moment hit (lenient), by label.
    pub missed: Vec<String>,
}

/// Scores `moments` (ranked: rank 1 first) against `reference`. A moment without a grounded quote position is
/// looked up in `transcript` (within 2 minutes of its cuts) when one is given.
pub fn evaluate(
    moments: &[Moment],
    reference: &[ReferenceMoment],
    transcript: Option<&Transcript>,
    opts: &EvalOptions,
) -> EvalReport {
    let mut ranked: Vec<&Moment> = moments.iter().collect();
    ranked.sort_by_key(|m| m.rank);
    let index = transcript.map(WordIndex::new);
    let quote_at: Vec<Option<f64>> = ranked
        .iter()
        .map(|m| {
            m.quote_span.map(|s| s.start).or_else(|| {
                let (index, first, last) = (index.as_ref()?, m.pieces.first()?, m.pieces.last()?);
                let range = index.tokens_between(first.start - 120.0, last.end + 120.0);
                index.locate(&m.quote, range, first.start).map(|at| at.span.start)
            })
        })
        .collect();
    let lenient = |m: &Moment, r: &ReferenceMoment| {
        let slack = opts.lenient_slack_s;
        m.pieces.iter().any(|p| r.spans.iter().any(|s| p.start - slack <= s.end && p.end + slack >= s.start))
    };
    let pointed = |at: Option<f64>, r: &ReferenceMoment| {
        let slack = opts.pointed_slack_s;
        at.is_some_and(|t| r.spans.iter().any(|s| s.start - slack <= t && t <= s.end + slack))
    };
    let score = |picked: &[usize]| Hits {
        moments: picked.len(),
        lenient: reference.iter().filter(|r| picked.iter().any(|&i| lenient(ranked[i], r))).count(),
        pointed: reference.iter().filter(|r| picked.iter().any(|&i| pointed(quote_at[i], r))).count(),
    };

    let all: Vec<usize> = (0..ranked.len()).collect();
    let top = opts.tops.iter().filter(|&&n| n < ranked.len()).map(|&n| score(&all[..n])).collect();
    let montage = opts.montage_s.map(|target| {
        let (mut picked, mut airtime) = (vec![], 0.0);
        for (i, m) in ranked.iter().enumerate() {
            if airtime >= target {
                break;
            }
            airtime +=
                m.pieces.iter().map(|p| p.len()).sum::<f64>() + if picked.is_empty() { 0.0 } else { opts.bumper_s };
            picked.push(i);
        }
        score(&picked)
    });
    let mut lengths: Vec<f64> = ranked.iter().map(|m| m.pieces.iter().map(|p| p.len()).sum()).collect();
    lengths.sort_by(f64::total_cmp);
    EvalReport {
        reference: reference.len(),
        all: score(&all),
        top,
        montage,
        unmatched_moments: ranked.iter().filter(|m| !reference.iter().any(|r| lenient(m, r))).count(),
        quotes_located: quote_at.iter().filter(|q| q.is_some()).count(),
        median_length_s: lengths.get(lengths.len() / 2).copied().unwrap_or(0.0),
        missed: reference.iter().filter(|r| !ranked.iter().any(|m| lenient(m, r))).map(|r| r.label.clone()).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::tests::moment;

    fn reference() -> Vec<ReferenceMoment> {
        let r = |label: &str, start: f64, end: f64| ReferenceMoment {
            label: label.into(),
            spans: vec![Span { start, end }],
        };
        vec![r("a", 100.0, 110.0), r("b", 500.0, 520.0), r("c", 900.0, 905.0)]
    }

    #[test]
    fn lenient_and_pointed_hits() {
        // Rank 1: overlaps "a" and its quote is inside it. Rank 2: cut 4 s after "b" ends (lenient), quote 30 s
        // away (not pointed). Rank 3: nowhere near anything.
        let mut m1 = moment(1, &[(95.0, 104.0)]);
        m1.quote_span = Some(Span { start: 101.0, end: 103.0 });
        let mut m2 = moment(2, &[(524.0, 530.0)]);
        m2.quote_span = Some(Span { start: 550.0, end: 552.0 });
        let m3 = moment(3, &[(2000.0, 2010.0)]);
        let opts = EvalOptions { tops: vec![1, 2], montage_s: Some(15.0), bumper_s: 1.0, ..Default::default() };
        let report = evaluate(&[m3, m2, m1], &reference(), None, &opts);
        assert_eq!(report.all, Hits { moments: 3, lenient: 2, pointed: 1 });
        assert_eq!(
            report.top,
            [Hits { moments: 1, lenient: 1, pointed: 1 }, Hits { moments: 2, lenient: 2, pointed: 1 }]
        );
        // 9 s + 1 s bumper + 6 s = 16 s >= 15 s: the montage holds ranks 1 and 2.
        assert_eq!(report.montage, Some(Hits { moments: 2, lenient: 2, pointed: 1 }));
        assert_eq!((report.unmatched_moments, report.quotes_located), (1, 2));
        assert_eq!(report.missed, ["c"]);
        assert_eq!(report.median_length_s, 9.0);
    }

    #[test]
    fn quotes_without_positions_are_found_in_the_transcript() {
        let t = crate::testutil::worded(&[(100.0, "this is the line that lands it")]);
        let mut m = moment(1, &[(80.0, 90.0)]);
        m.quote = "the line that lands it".into();
        let report = evaluate(&[m], &reference(), Some(&t), &EvalOptions::default());
        assert_eq!(report.quotes_located, 1);
        assert_eq!(report.all, Hits { moments: 1, lenient: 0, pointed: 1 });
    }

    #[test]
    fn reads_both_reference_shapes() {
        let path = crate::testutil::scratch_dir("reference").join("ref.json");
        std::fs::write(
            &path,
            r#"[{"label": "x", "start": 1, "end": 2}, {"spans": [{"start": 3, "end": 4}, {"start": 9, "end": 10}]}]"#,
        )
        .unwrap();
        let r = load_reference(&path).unwrap();
        assert_eq!(r[0], ReferenceMoment { label: "x".into(), spans: vec![Span { start: 1.0, end: 2.0 }] });
        assert_eq!((r[1].label.as_str(), r[1].spans.len()), ("#2", 2));
    }
}
