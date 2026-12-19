//! Grounding: the model's payoff line must be found in the transcript it was shown, and its time comes from
//! the word timings there, never from the model.

use std::ops::Range;

use crate::moments::Span;
use crate::transcript::Transcript;

/// A piece of a quote this long (in words) may match loosely; shorter ones must match exactly.
const LOOSE_MIN_WORDS: usize = 3;
/// Loose matches need at least this similarity (2 x common words in order / total words).
const MIN_RATIO: f32 = 0.6;
/// Longer quote pieces are cut to this many words (a payoff line, not a paragraph).
const MAX_PIECE_WORDS: usize = 40;

/// Lowercase words without punctuation: letters and digits in any script, apostrophes inside words kept.
pub fn normalise(text: &str) -> Vec<String> {
    text.to_lowercase()
        .chars()
        .map(|c| match c {
            '\u{2019}' | '\'' => '\'',
            c if c.is_alphanumeric() => c,
            _ => ' ',
        })
        .collect::<String>()
        .split_whitespace()
        .map(|w| w.trim_matches('\''))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// Where a quote was found.
#[derive(Debug, Clone, PartialEq)]
pub struct Located {
    /// From the first matched word's start to the last matched word's end.
    pub span: Span,
    /// The transcript's words over that span.
    pub text: String,
    /// Mean similarity of the matched pieces, 0-1.
    pub ratio: f32,
}

/// The transcript's words as normalised tokens, each pointing back at its word's timing.
pub struct WordIndex {
    words: Vec<(f64, f64, String)>,
    tokens: Vec<(String, usize)>,
    segment_tokens: Vec<Range<usize>>,
}

impl WordIndex {
    pub fn new(t: &Transcript) -> Self {
        let (mut words, mut tokens, mut segment_tokens) = (vec![], vec![], vec![]);
        for seg in &t.segments {
            let first = tokens.len();
            for w in &seg.words {
                for tok in normalise(&w.text) {
                    tokens.push((tok, words.len()));
                }
                words.push((w.start, w.end, w.text.trim().to_string()));
            }
            segment_tokens.push(first..tokens.len());
        }
        Self { words, tokens, segment_tokens }
    }

    /// The tokens of a contiguous run of segments.
    pub fn tokens_of(&self, segments: &Range<usize>) -> Range<usize> {
        match (
            self.segment_tokens.get(segments.start),
            segments.end.checked_sub(1).and_then(|i| self.segment_tokens.get(i)),
        ) {
            (Some(a), Some(b)) if segments.start < segments.end => a.start..b.end,
            _ => 0..0,
        }
    }

    /// Finds `quote` among the tokens in `range`. The quote is split into pieces at " / " and "..." (a
    /// model may join lines); each piece of at least 3 words must match a run of words with similarity of
    /// at least 0.6, a quote without such a piece must match exactly. Equally good matches go to the one
    /// nearest `hint` (the model's own timestamp: only a tie-breaker). `None` when nothing matches.
    pub fn locate(&self, quote: &str, range: Range<usize>, hint: f64) -> Option<Located> {
        let pieces: Vec<Vec<String>> = quote
            .split(" / ")
            .flat_map(|p| p.split("..."))
            .flat_map(|p| p.split('\u{2026}'))
            .map(|p| normalise(p).into_iter().take(MAX_PIECE_WORDS).collect::<Vec<_>>())
            .filter(|p| !p.is_empty())
            .collect();
        let long: Vec<&Vec<String>> = pieces.iter().filter(|p| p.len() >= LOOSE_MIN_WORDS).collect();
        let found: Vec<(usize, usize, f32)> = if long.is_empty() {
            // Short payoffs ("GG", "let's go") are matched whole and exactly.
            let whole: Vec<String> = pieces.concat();
            self.best_match(&whole, range, hint).filter(|m| m.2 >= 1.0).into_iter().collect()
        } else {
            long.iter().filter_map(|p| self.best_match(p, range.clone(), hint)).filter(|m| m.2 >= MIN_RATIO).collect()
        };
        let first = found.iter().map(|m| m.0).min()?;
        let last = found.iter().map(|m| m.1).max()?;
        let (w0, w1) = (self.tokens[first].1, self.tokens[last].1);
        let text = self.words[w0..=w1].iter().map(|w| w.2.as_str()).filter(|w| !w.is_empty()).collect::<Vec<_>>();
        Some(Located {
            span: Span { start: self.words[w0].0, end: self.words[w1].1 },
            text: text.join(" "),
            ratio: found.iter().map(|m| m.2).sum::<f32>() / found.len() as f32,
        })
    }

    /// The best run for `q`: (first matched token, last matched token, similarity).
    fn best_match(&self, q: &[String], range: Range<usize>, hint: f64) -> Option<(usize, usize, f32)> {
        if q.is_empty() {
            return None;
        }
        let range = range.start.min(self.tokens.len())..range.end.min(self.tokens.len());
        let mut best: Option<(f32, f64, usize, usize)> = None;
        for i in range.clone() {
            let slice = &self.tokens[i..(i + q.len()).min(range.end)];
            let Some((common, first, last)) = lcs(q, slice) else { continue };
            let ratio = 2.0 * common as f32 / (q.len() + slice.len()) as f32;
            let (a, b) = (i + first, i + last);
            let distance = (self.words[self.tokens[a].1].0 - hint).abs();
            let better = match best {
                None => true,
                Some((r, d, _, _)) => ratio > r + 1e-6 || ((ratio - r).abs() <= 1e-6 && distance < d),
            };
            if better {
                best = Some((ratio, distance, a, b));
            }
        }
        best.map(|(r, _, a, b)| (a, b, r))
    }
}

/// Longest common subsequence of `q` and the slice's tokens: (length, first and last matched slice index).
fn lcs(q: &[String], slice: &[(String, usize)]) -> Option<(usize, usize, usize)> {
    let (n, m) = (q.len(), slice.len());
    let mut dp = vec![vec![0u16; m + 1]; n + 1];
    for i in 0..n {
        for j in 0..m {
            dp[i + 1][j + 1] = if q[i] == slice[j].0 { dp[i][j] + 1 } else { dp[i][j + 1].max(dp[i + 1][j]) };
        }
    }
    let (mut i, mut j, mut matched) = (n, m, vec![]);
    while i > 0 && j > 0 {
        if q[i - 1] == slice[j - 1].0 && dp[i][j] == dp[i - 1][j - 1] + 1 {
            matched.push(j - 1);
            (i, j) = (i - 1, j - 1);
        } else if dp[i - 1][j] >= dp[i][j - 1] {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    Some((matched.len(), *matched.last()?, *matched.first()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::{Segment, Word};

    /// Segments of words 0.5 s apart, each word 0.4 s long.
    pub(crate) fn worded(lines: &[(f64, &str)]) -> Transcript {
        let segments = lines
            .iter()
            .map(|&(start, text)| {
                let words: Vec<Word> = text
                    .split_whitespace()
                    .enumerate()
                    .map(|(i, w)| Word {
                        start: start + 0.5 * i as f64,
                        end: start + 0.5 * i as f64 + 0.4,
                        text: w.into(),
                        prob: 0.9,
                    })
                    .collect();
                let end = words.last().map_or(start, |w| w.end);
                Segment { start, end, text: text.into(), words, speaker: None }
            })
            .collect();
        Transcript { model: "test".into(), language: None, segments }
    }

    fn index() -> (Transcript, WordIndex) {
        let t = worded(&[
            (100.0, "Okay this time we definitely won't fall off the bridge."),
            (105.0, "Famous last words."),
            (110.0, "We fell off the bridge."),
            (115.0, "GG"),
            (200.0, "We fell off the bridge."),
        ]);
        let idx = WordIndex::new(&t);
        (t, idx)
    }

    #[test]
    fn normalises_case_and_punctuation() {
        assert_eq!(normalise("We WON'T  fall... off—the 'bridge'!"), ["we", "won't", "fall", "off", "the", "bridge"]);
        assert_eq!(normalise("Café, ¿qué tal?"), ["café", "qué", "tal"]);
        assert_eq!(normalise("it\u{2019}s"), ["it's"]);
    }

    #[test]
    fn exact_quote_gets_word_times() {
        let (_, idx) = index();
        let all = 0..idx.tokens.len();
        let at = idx.locate("We fell off the bridge.", all.clone(), 110.0).unwrap();
        assert_eq!(at.span, Span { start: 110.0, end: 112.4 });
        assert_eq!((at.text.as_str(), at.ratio), ("We fell off the bridge.", 1.0));
        // The same line later on: the hint decides.
        assert_eq!(idx.locate("we fell off the bridge", all, 190.0).unwrap().span.start, 200.0);
    }

    #[test]
    fn loose_quotes_match_and_inventions_do_not() {
        let (_, idx) = index();
        let all = 0..idx.tokens.len();
        // One word misheard, punctuation and case differ.
        let at = idx.locate("okay this time we DEFINITELY won't fall of the bridge", all.clone(), 0.0).unwrap();
        assert_eq!(at.span, Span { start: 100.0, end: 104.9 });
        assert!(at.ratio > 0.85 && at.ratio < 1.0);
        assert!(idx.locate("that boss fight was the best thing all night", all.clone(), 0.0).is_none());
        // A short payoff must be exact.
        assert_eq!(idx.locate("GG!", all.clone(), 0.0).unwrap().span, Span { start: 115.0, end: 115.4 });
        assert!(idx.locate("good game", all, 0.0).is_none());
    }

    #[test]
    fn joined_lines_cover_both_pieces() {
        let (_, idx) = index();
        let at = idx.locate("Famous last words. / We fell off the bridge.", 0..idx.tokens.len(), 105.0).unwrap();
        assert_eq!(at.span, Span { start: 105.0, end: 112.4 });
        assert_eq!(at.text, "Famous last words. We fell off the bridge.");
    }

    #[test]
    fn only_searches_the_given_segments() {
        let (_, idx) = index();
        let tokens = idx.tokens_of(&(4..5));
        assert_eq!(idx.locate("We fell off the bridge.", tokens, 110.0).unwrap().span.start, 200.0);
        assert!(idx.locate("Famous last words.", idx.tokens_of(&(4..5)), 105.0).is_none());
        assert_eq!(idx.tokens_of(&(2..2)), 0..0);
    }
}
