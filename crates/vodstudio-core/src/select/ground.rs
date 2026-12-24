//! Grounding: the model's payoff line must be found in the transcript it was shown, and its time comes from
//! the word timings there, never from the model.

use std::ops::Range;

use super::windows::parse_stamp;
use crate::moments::Span;
use crate::transcript::Transcript;

/// A piece of a quote this long (in words) may match loosely; shorter ones must match exactly.
const LOOSE_MIN_WORDS: usize = 3;
/// Loose matches need at least this similarity (2 x common words in order / total words).
const MIN_RATIO: f32 = 0.6;
/// Longer quote pieces are cut to this many words (a payoff line, not a paragraph).
const MAX_PIECE_WORDS: usize = 40;

/// `quote` without the times a window puts before its lines (`[0:23:48] First down`): a model told to copy a
/// line exactly may copy its time too, and those digits are no words anyone said.
fn without_stamps(quote: &str) -> String {
    let mut out = String::with_capacity(quote.len());
    let mut rest = quote;
    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        let inside = &rest[open + 1..];
        match inside.find(']') {
            Some(close) if parse_stamp(&inside[..close]).is_some() => rest = &inside[close + 1..],
            _ => {
                out.push('[');
                rest = inside;
            }
        }
    }
    out.push_str(rest);
    out
}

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

    /// The tokens of the words that start between `from` and `to` (words are in time order).
    pub fn tokens_between(&self, from: f64, to: f64) -> Range<usize> {
        let first = self.tokens.partition_point(|t| self.words[t.1].0 < from);
        let last = self.tokens.partition_point(|t| self.words[t.1].0 <= to);
        first..last.max(first)
    }

    /// Finds `quote` among the tokens in `range`. Line times copied with it (`[0:23:48]`) go; the quote is
    /// split into pieces at " / " and "..." (a model may join lines); each piece of at least 3 words must match
    /// a run of words with similarity of at least 0.6, a quote without such a piece must match exactly. Equally
    /// good matches go to the one nearest `hint` (the model's own timestamp: only a tie-breaker). `None` when
    /// nothing matches.
    pub fn locate(&self, quote: &str, range: Range<usize>, hint: f64) -> Option<Located> {
        let pieces: Vec<Vec<String>> = without_stamps(quote)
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
    use crate::testutil::worded;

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
    fn a_quote_copied_with_its_times_is_found() {
        // Windows show lines as `[h:mm:ss] text` (`!` before a loud one); a model may copy them as shown.
        let (_, idx) = index();
        let all = 0..idx.tokens.len();
        let at = idx.locate("[0:01:45] Famous last words.", all.clone(), 105.0).unwrap();
        assert_eq!((at.span.start, at.text.as_str()), (105.0, "Famous last words."));
        assert_eq!(idx.locate("[0:01:55] !GG", all.clone(), 115.0).unwrap().span.start, 115.0);
        let both = idx.locate("[0:01:45] Famous last words. / [0:01:50] We fell off the bridge.", all, 105.0);
        assert_eq!(both.unwrap().span, Span { start: 105.0, end: 112.4 });
        assert_eq!(without_stamps("[laugh?] [0:01:45] Famous [last] words"), "[laugh?]  Famous [last] words");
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
    fn tokens_by_time() {
        let (_, idx) = index();
        let range = idx.tokens_between(105.0, 112.0);
        assert_eq!(
            idx.locate("famous last words / we fell off the bridge", range.clone(), 105.0).unwrap().span.end,
            112.4
        );
        assert!(idx.locate("okay this time we definitely", range, 100.0).is_none());
        assert_eq!(idx.tokens_between(1000.0, 2000.0), idx.tokens.len()..idx.tokens.len());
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
