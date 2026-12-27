//! What the recognizer wrote, cleaned up: subword tokens joined into words, repetition loops collapsed, and the
//! lines it most likely invented dropped, each drop counted by the filter that made it.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::select::normalise;
use crate::transcript::{Segment, Word};

/// A recognizer token, seconds into the VOD.
#[derive(Debug, Clone, PartialEq)]
pub struct RawToken {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub p: f32,
}

/// A line as the recognizer wrote it.
#[derive(Debug, Clone, Default)]
pub struct RawSegment {
    pub tokens: Vec<RawToken>,
    /// The recognizer's probability that the line holds no speech.
    pub no_speech: f32,
    /// The mean log probability of its tokens.
    pub mean_logprob: f32,
}

/// Why a line was dropped: the filter that took it out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropReason {
    /// Only punctuation (a "." over music).
    Punctuation,
    /// The prompt leaking out in a quiet stretch: 4+ words, 80% of them the user's names and words, 2+ names.
    PromptEcho,
    /// A word or phrase repeated 10 or more times.
    Loop,
    /// Likely silence (no-speech probability over 0.6) and low confidence.
    Unsure,
    /// Voice activity detection found no speech within 2.5 s of it.
    OutsideSpeech,
}

/// Lines dropped, counted by filter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Drops {
    pub punctuation: usize,
    pub prompt_echo: usize,
    pub loops: usize,
    pub unsure: usize,
    pub outside_speech: usize,
}

impl Drops {
    pub fn add(&mut self, why: DropReason) {
        *match why {
            DropReason::Punctuation => &mut self.punctuation,
            DropReason::PromptEcho => &mut self.prompt_echo,
            DropReason::Loop => &mut self.loops,
            DropReason::Unsure => &mut self.unsure,
            DropReason::OutsideSpeech => &mut self.outside_speech,
        } += 1;
    }

    /// Lines the recognizer garbled or invented (all but those outside speech): what decides a redo.
    pub fn noise(&self) -> usize {
        self.punctuation + self.prompt_echo + self.loops + self.unsure
    }

    pub fn total(&self) -> usize {
        self.noise() + self.outside_speech
    }

    /// `2 punctuation only, 1 outside speech`: the filters that dropped something.
    pub fn describe(&self) -> String {
        [
            (self.punctuation, "punctuation only"),
            (self.prompt_echo, "echoing prompt"),
            (self.loops, "loop"),
            (self.unsure, "unsure in silence"),
            (self.outside_speech, "outside speech"),
        ]
        .iter()
        .filter(|(n, _)| *n > 0)
        .map(|(n, what)| format!("{n} {what}"))
        .collect::<Vec<_>>()
        .join(", ")
    }
}

/// Joins subword tokens into words: a token that starts with a space begins a new word.
pub fn words_from_tokens(tokens: &[RawToken]) -> Vec<Word> {
    let mut words: Vec<(Word, usize)> = Vec::new();
    for t in tokens {
        let starts_word = t.text.starts_with(' ') || words.is_empty();
        if starts_word {
            words.push((Word { start: t.start, end: t.end, text: t.text.trim_start().to_string(), prob: t.p }, 1));
        } else if let Some((w, n)) = words.last_mut() {
            w.text.push_str(&t.text);
            w.end = w.end.max(t.end);
            w.prob += t.p;
            *n += 1;
        }
    }
    words
        .into_iter()
        .map(|(mut w, n)| {
            w.prob /= n as f32;
            w.end = w.end.max(w.start);
            w
        })
        .filter(|w| !w.text.trim().is_empty())
        .collect()
}

/// Collapses runs of more than 4 identical words (a recognizer loop: "go go go go go go ...") to the first
/// three, the third tagged `[xN]` and stretched to the run's end. Returns the longest run seen.
pub fn collapse_loops(words: Vec<Word>) -> (Vec<Word>, usize) {
    let key = |w: &Word| normalise(&w.text).concat();
    let (mut out, mut longest, mut i) = (Vec::with_capacity(words.len()), 1, 0);
    while i < words.len() {
        let k = key(&words[i]);
        let mut j = i;
        while !k.is_empty() && j + 1 < words.len() && key(&words[j + 1]) == k {
            j += 1;
        }
        let run = j - i + 1;
        longest = longest.max(run);
        if run > 4 {
            out.extend_from_slice(&words[i..i + 3]);
            let last = out.last_mut().expect("three words pushed");
            last.text = format!("{} [x{run}]", last.text);
            last.end = words[j].end;
        } else {
            out.extend_from_slice(&words[i..=j]);
        }
        i = j + 1;
    }
    (out, longest)
}

/// Collapses a phrase of 2-6 words said 3 or more times in a row (a recognizer loop on music or silence: "a b c a
/// b c a b c") to its first saying, its last word tagged `[xN]` and stretched to the loop's end. Returns the most
/// words a loop covered (0 when there's none).
pub fn collapse_phrase_loops(words: Vec<Word>) -> (Vec<Word>, usize) {
    let keys: Vec<String> = words.iter().map(|w| normalise(&w.text).concat()).collect();
    let (mut out, mut most, mut i) = (Vec::with_capacity(words.len()), 0, 0);
    'words: while i < words.len() {
        for n in 2..=6 {
            if i + 3 * n > words.len() {
                break;
            }
            let phrase = &keys[i..i + n];
            if phrase.iter().any(String::is_empty) {
                continue;
            }
            let mut reps = 1;
            while i + (reps + 1) * n <= words.len() && keys[i + reps * n..i + (reps + 1) * n] == *phrase {
                reps += 1;
            }
            if reps >= 3 {
                out.extend_from_slice(&words[i..i + n]);
                let last = out.last_mut().expect("a phrase was pushed");
                last.text = format!("{} [x{reps}]", last.text);
                last.end = words[i + reps * n - 1].end;
                most = most.max(reps * n);
                i += reps * n;
                continue 'words;
            }
        }
        out.push(words[i].clone());
        i += 1;
    }
    (out, most)
}

/// Whether a chunk's pass went wrong: half or more of its lines (and at least 5) dropped as noise or invented, the
/// sign of one bad window repeated through the rest of the chunk. It's then recognized again, each window on its
/// own.
pub fn needs_redo(kept: usize, dropped: usize) -> bool {
    dropped >= 5 && dropped >= kept
}

/// How near speech (seconds) a recognized line must be to count as spoken.
const NEAR_SPEECH_S: f64 = 2.5;

/// A stretch this long between lines, holding this much detected speech, is heard again.
pub const UNHEARD_S: f64 = 10.0;
pub const SPOKEN_S: f64 = 3.0;

/// Stretches between lines (and before the first and after the last, within `bounds`), `min_s` or longer, in which
/// voice activity detection found `spoken_s` or more of speech (it finds speech in bursts, a few seconds each):
/// speech the recognizer skipped, as a 30-s window that jumps ahead over a crowd's roar does. In time order.
pub fn unheard(
    lines: &[Segment],
    speech: &[(f64, f64)],
    bounds: (f64, f64),
    min_s: f64,
    spoken_s: f64,
) -> Vec<(f64, f64)> {
    let mut covered: Vec<(f64, f64)> = lines.iter().map(|s| (s.start, s.end)).collect();
    covered.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut gaps, mut at) = (vec![], bounds.0);
    for (s, e) in covered {
        if s - at >= min_s {
            gaps.push((at, s));
        }
        at = at.max(e);
    }
    if bounds.1 - at >= min_s {
        gaps.push((at, bounds.1));
    }
    let spoken = |(a, b): (f64, f64)| speech.iter().map(|&(s, e)| (e.min(b) - s.max(a)).max(0.0)).sum::<f64>();
    gaps.retain(|&gap| spoken(gap) >= spoken_s);
    gaps
}

/// What a stretch heard again says inside `gap`: the words of `heard` that start there, as lines (the audio heard
/// either side of the gap was recognized already).
pub fn within(heard: Vec<Segment>, gap: (f64, f64)) -> Vec<Segment> {
    heard
        .into_iter()
        .filter_map(|s| {
            let words: Vec<Word> = s.words.into_iter().filter(|w| w.start >= gap.0 && w.start < gap.1).collect();
            let (start, end) = (words.first()?.start, words.last()?.end);
            let text = words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
            Some(Segment { start, end, text, words, speaker: None })
        })
        .collect()
}

/// Whether a recognized line was spoken: voice activity detection found speech under it or within 2.5 s. Lines
/// far from any speech are whisper's inventions over silence or music ("you", "thank you" every 30 s); short real
/// lines over game audio often sit just outside the spans it finds, so nearness decides, not overlap.
pub fn in_speech(start: f64, end: f64, speech: &[(f64, f64)]) -> bool {
    speech.iter().any(|&(a, b)| start < b + NEAR_SPEECH_S && end > a - NEAR_SPEECH_S)
}

/// Words the recognizer likes to invent in silence when they are in its prompt: the user's vocabulary, plus
/// the classic "thank you".
pub fn hallucination_vocabulary(vocabulary: &[String]) -> (HashSet<String>, HashSet<String>) {
    let names: HashSet<String> = vocabulary.iter().flat_map(|v| normalise(v)).collect();
    let mut all = names.clone();
    all.extend(["thank", "thanks", "you"].map(String::from));
    (names, all)
}

/// Why a line is most likely invented, if it is: the prompt echoed, a loop of 10 or more, or unsure in silence.
pub fn invented(
    words: &[Word],
    names: &HashSet<String>,
    vocab: &HashSet<String>,
    longest_run: usize,
    no_speech: f32,
    mean_logprob: f32,
) -> Option<DropReason> {
    let toks: Vec<String> = words.iter().flat_map(|w| normalise(&w.text)).collect();
    let in_vocab = toks.iter().filter(|t| vocab.contains(*t)).count();
    let distinct_names: HashSet<&String> = toks.iter().filter(|t| names.contains(*t)).collect();
    if toks.len() >= 4 && in_vocab * 5 >= toks.len() * 4 && distinct_names.len() >= 2 {
        Some(DropReason::PromptEcho)
    } else if longest_run >= 10 {
        Some(DropReason::Loop)
    } else if no_speech > 0.6 && mean_logprob < -0.8 {
        Some(DropReason::Unsure)
    } else {
        None
    }
}

/// A line from recognized tokens, cleaned up, or the filter that dropped it.
pub fn clean_segment(
    tokens: &[RawToken],
    names: &HashSet<String>,
    vocab: &HashSet<String>,
    no_speech: f32,
    mean_logprob: f32,
) -> Result<Segment, DropReason> {
    let (words, run) = collapse_loops(words_from_tokens(tokens));
    let (words, phrase) = collapse_phrase_loops(words);
    // Only punctuation (a "." over music) is noise, not speech.
    if !words.iter().any(|w| !normalise(&w.text).is_empty()) {
        return Err(DropReason::Punctuation);
    }
    if let Some(why) = invented(&words, names, vocab, run.max(phrase), no_speech, mean_logprob) {
        return Err(why);
    }
    let text = words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
    Ok(Segment { start: words[0].start, end: words[words.len() - 1].end, text, words, speaker: None })
}

/// A pass's lines, cleaned up, and what each filter dropped (lines without tokens aren't lines at all).
pub fn clean(raw: Vec<RawSegment>, names: &HashSet<String>, vocab: &HashSet<String>) -> (Vec<Segment>, Drops) {
    let (mut kept, mut drops) = (vec![], Drops::default());
    for seg in raw.iter().filter(|s| !s.tokens.is_empty()) {
        match clean_segment(&seg.tokens, names, vocab, seg.no_speech, seg.mean_logprob) {
            Ok(s) => kept.push(s),
            Err(why) => drops.add(why),
        }
    }
    (kept, drops)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(text: &str, start: f64, end: f64) -> RawToken {
        RawToken { text: text.into(), start, end, p: 0.5 }
    }

    fn words(texts: &[&str]) -> Vec<Word> {
        texts
            .iter()
            .enumerate()
            .map(|(i, t)| Word { start: i as f64, end: i as f64 + 0.5, text: (*t).into(), prob: 0.9 })
            .collect()
    }

    #[test]
    fn joins_subword_tokens() {
        let w = words_from_tokens(&[
            tok(" We", 1.0, 1.2),
            tok(" fell", 1.2, 1.5),
            tok(" off", 1.5, 1.7),
            tok(" bri", 1.7, 1.9),
            tok("dge", 1.9, 2.2),
            tok(".", 2.2, 2.3),
        ]);
        let texts: Vec<&str> = w.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["We", "fell", "off", "bridge."]);
        assert_eq!((w[3].start, w[3].end), (1.7, 2.3));
    }

    #[test]
    fn collapses_loops() {
        let (w, longest) = collapse_loops(words(&["go", "go", "Go!", "go", "go", "go", "now"]));
        let texts: Vec<&str> = w.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["go", "go", "Go! [x6]", "now"]);
        assert_eq!((longest, w[2].end), (6, 5.5));
        let (w, _) = collapse_loops(words(&["no", "no", "no", "no"]));
        assert_eq!(w.len(), 4, "four in a row is speech, not a loop");
    }

    #[test]
    fn spots_invented_segments_and_says_why() {
        let (names, vocab) = hallucination_vocabulary(&["Alex".into(), "Sam Rivers".into()]);
        let quiet_names = words(&["Thank", "you", "Alex,", "Sam."]);
        assert_eq!(invented(&quiet_names, &names, &vocab, 1, 0.1, -0.2), Some(DropReason::PromptEcho));
        let speech = words(&["Alex", "and", "Sam", "fell", "off", "the", "bridge"]);
        assert_eq!(invented(&speech, &names, &vocab, 1, 0.1, -0.2), None);
        assert_eq!(invented(&speech, &names, &vocab, 12, 0.1, -0.2), Some(DropReason::Loop), "a long loop");
        assert_eq!(invented(&speech, &names, &vocab, 1, 0.8, -1.0), Some(DropReason::Unsure), "quiet and unsure");
        let toks: Vec<RawToken> = [" Thank", " you", " Alex", " Sam"]
            .iter()
            .enumerate()
            .map(|(i, t)| tok(t, i as f64, i as f64 + 0.4))
            .collect();
        assert_eq!(clean_segment(&toks, &names, &vocab, 0.1, -0.2).unwrap_err(), DropReason::PromptEcho);
        let seg = clean_segment(&toks[..2], &names, &vocab, 0.1, -0.2).unwrap();
        assert_eq!((seg.text.as_str(), seg.start, seg.end), ("Thank you", 0.0, 1.4));
    }

    #[test]
    fn counts_drops_by_filter() {
        let (names, vocab) = hallucination_vocabulary(&[]);
        let seg = |tokens: Vec<RawToken>, no_speech| RawSegment { tokens, no_speech, mean_logprob: -1.0 };
        let raw = vec![
            seg(vec![tok(".", 1.0, 1.1)], 0.1),
            seg(vec![tok(" you", 2.0, 2.2)], 0.9),
            seg(vec![], 0.9),
            seg(vec![tok(" Hi", 3.0, 3.2)], 0.1),
        ];
        let (kept, mut drops) = clean(raw, &names, &vocab);
        assert_eq!(kept.len(), 1);
        assert_eq!((drops.punctuation, drops.unsure, drops.noise()), (1, 1, 2), "a line without tokens isn't one");
        drops.add(DropReason::OutsideSpeech);
        assert_eq!(
            (drops.total(), drops.describe()),
            (3, "1 punctuation only, 1 unsure in silence, 1 outside speech".into())
        );
    }

    #[test]
    fn lines_outside_speech_are_not_spoken() {
        let speech = [(10.0, 20.0), (30.0, 31.0)];
        assert!(in_speech(12.0, 15.0, &speech));
        assert!(in_speech(21.0, 21.4, &speech), "a short line just past what detection found");
        assert!(!in_speech(24.0, 24.3, &speech), "\"you\" in the silence between");
        assert!(!in_speech(40.0, 41.0, &speech));
    }

    #[test]
    fn speech_without_words_is_found() {
        let line = |start: f64, end: f64| Segment { start, end, text: "x".into(), words: vec![], speaker: None };
        let lines = [line(41.0, 42.0), line(18.0, 19.4)];
        // Bursts of speech (5.5 s of it) in the 21.6 s between the lines, heard as nothing; the quiet before the first
        // line and after the last is no gap.
        let bursts = [(17.5, 18.5), (20.0, 23.0), (25.0, 27.5), (41.0, 42.0)];
        assert_eq!(unheard(&lines, &bursts, (0.0, 60.0), 10.0, 3.0), [(19.4, 41.0)]);
        // Less speech in it than asked for, or a shorter gap: none.
        assert!(unheard(&lines, &bursts, (0.0, 60.0), 10.0, 6.0).is_empty());
        assert!(unheard(&lines, &bursts, (0.0, 60.0), 25.0, 3.0).is_empty());
        // Speech with no line at all.
        assert_eq!(unheard(&[], &[(100.0, 112.0)], (95.0, 120.0), 10.0, 3.0), [(95.0, 120.0)]);
    }

    #[test]
    fn a_stretch_heard_again_gives_only_its_gap() {
        let w = |text: &str, start: f64| Word { start, end: start + 0.4, text: text.into(), prob: 0.9 };
        let words = vec![w("goal", 19.0), w("touchdown", 25.0), w("pass", 25.5)];
        let heard = vec![Segment { start: 19.0, end: 25.9, text: "goal touchdown pass".into(), words, speaker: None }];
        let found = within(heard, (19.4, 41.0));
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].text.as_str(), found[0].start, found[0].end), ("touchdown pass", 25.0, 25.9));
    }

    #[test]
    fn a_chunk_mostly_dropped_is_redone() {
        assert!(needs_redo(0, 70), "a run of \".\" lines");
        assert!(needs_redo(5, 5));
        assert!(!needs_redo(150, 4), "a few inventions in a good chunk");
        assert!(!needs_redo(0, 3), "a quiet chunk");
    }

    #[test]
    fn punctuation_alone_is_not_speech() {
        let (names, vocab) = hallucination_vocabulary(&[]);
        let dot = clean_segment(&[tok(".", 1.0, 1.1)], &names, &vocab, 0.1, -0.1);
        assert_eq!(dot.unwrap_err(), DropReason::Punctuation);
        let said = clean_segment(&[tok(" Hi", 1.0, 1.2), tok(".", 1.2, 1.3)], &names, &vocab, 0.1, -0.1).unwrap();
        assert_eq!(said.text, "Hi.");
    }

    #[test]
    fn collapses_phrase_loops() {
        // A 4-word phrase said three times, then something else: one saying is kept, tagged, stretched.
        let (out, most) =
            collapse_phrase_loops(words(&["a", "b", "c", "d", "a", "b", "c", "d", "a", "b", "c", "d", "e"]));
        let texts: Vec<&str> = out.iter().map(|w| w.text.as_str()).collect();
        assert_eq!((texts, most), (vec!["a", "b", "c", "d [x3]", "e"], 12));
        assert_eq!(out[3].end, 11.5);
        // Said twice is speech, not a loop.
        let (out, most) = collapse_phrase_loops(words(&["no", "way", "no", "way", "really"]));
        assert_eq!((out.len(), most), (5, 0));
    }
}
