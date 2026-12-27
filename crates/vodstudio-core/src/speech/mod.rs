//! Speech recognition as stages over an [`Engine`] (whisper.cpp: [`WhisperTranscriber`], cargo feature `whisper`;
//! `cuda` adds the GPU). One pass over the audio plans 10-minute chunks cut at quiet points ([`audio`]); the
//! language is detected once from several stretches ([`language`]); then each chunk is read on its own, checked for
//! speech by voice activity detection (a chunk without any is skipped), recognized, and cleaned up ([`cleanup`]):
//! loops collapsed, invented lines dropped (whisper writes "you" and "thank you" over silence and music), each drop
//! counted by filter. A chunk whose pass went wrong is recognized again, window by window.

pub mod audio;
pub mod cleanup;
pub mod language;
#[cfg(feature = "whisper")]
mod whisper;
#[cfg(feature = "whisper")]
pub mod worker;

use std::time::Instant;

pub use cleanup::{Drops, RawSegment, RawToken};
#[cfg(feature = "whisper")]
pub use whisper::WhisperTranscriber;

use self::audio::Audio;
use self::cleanup::{SPOKEN_S, UNHEARD_S, clean, hallucination_vocabulary, in_speech, needs_redo, unheard, within};
use crate::cancel::CancelToken;
use crate::media::AUDIO_RATE;
use crate::transcript::{AudioInput, Segment, TranscribeEvent, TranscribeOptions};
use crate::{Error, Result};

/// Chunk length and how far from each mark a cut may move to a quiet point, seconds.
const CHUNK_S: f64 = 600.0;
const SEARCH_S: f64 = 10.0;
/// Audio either side of a stretch heard again, seconds: a recognizer reads a stretch better with some around it.
const AROUND_S: f64 = 5.0;

/// A speech recognizer the stages drive: whisper.cpp today; another one plugs in here.
pub trait Engine {
    /// How likely each language is in 30 s of audio: (code, probability), every language in the same order.
    fn languages(&mut self, window: &[f32]) -> Result<Vec<(String, f32)>>;
    /// Where `samples` (`offset_s` into the VOD) hold speech; `None` without voice activity detection.
    fn speech(&mut self, samples: &[f32], offset_s: f64) -> Option<Vec<(f64, f64)>>;
    /// One pass over `samples` (`offset_s` into the VOD): its lines as recognized, times in VOD time. `progress`
    /// gets the fraction of the pass done.
    fn recognize(
        &mut self,
        samples: &[f32],
        offset_s: f64,
        pass: &Pass<'_>,
        progress: &dyn Fn(f32),
    ) -> Result<Vec<RawSegment>>;
}

/// How a recognizer times the start of each word (its end is whisper's estimate either way): by dynamic time warping
/// over cross-attention heads that follow the audio, or by whisper's own timestamp estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WordTiming {
    /// The alignment heads whisper.cpp knows for an official family (`small`, `large-v3-turbo`; a quantized form's id
    /// works too).
    Family(&'static str),
    /// Every head of the top `n` decoder layers: for a model whose alignment heads aren't known.
    TopLayers(u32),
    /// Whisper's timestamp estimate alone.
    Estimate,
}

/// How a pass recognizes.
pub struct Pass<'a> {
    /// None: the engine's own guess.
    pub language: Option<&'a str>,
    /// Each 30-s window gets the text of the windows before it (the prompt starts it off): more of the speech
    /// is kept, but one bad window (a "." over intro music) can repeat through the rest of the chunk.
    pub carry: bool,
    /// Names and words to expect.
    pub prompt: &'a str,
    /// On a state of its own: what the recognizer keeps between passes (whisper.cpp's random state for the sampling
    /// it falls back to on hard audio) stays as it was, so the passes after it decode as they would without it.
    pub apart: bool,
}

/// What the stages recognized.
pub struct Recognized {
    /// Cleaned up, in time order.
    pub segments: Vec<Segment>,
    /// The language every chunk was recognized in; none: the engine's guess per chunk.
    pub language: Option<String>,
}

/// Runs the stages over `audio` with `engine`.
pub fn transcribe(
    engine: &mut dyn Engine,
    audio: &AudioInput,
    opts: &TranscribeOptions,
    report: &(dyn Fn(TranscribeEvent<'_>) + Sync),
    cancel: &CancelToken,
) -> Result<Recognized> {
    let mut wav = Audio::open(&audio.path)?;
    let plan = audio::plan(&mut wav, CHUNK_S, SEARCH_S)?;
    // One language for every chunk: the one asked for, or the one heard most across the audio. An engine that
    // can't tell (an English-only model) is left to detect per chunk.
    let language = match opts.language.as_deref() {
        Some(code) if code != "auto" => Some(code.to_string()),
        _ => match language::detect(engine, &mut wav, &plan, cancel) {
            Ok((code, confidence, probes)) => {
                report(TranscribeEvent::Language { code: &code, confidence, probes });
                Some(code)
            }
            Err(Error::Cancelled) => return Err(Error::Cancelled),
            Err(_) => None,
        },
    };
    let (names, vocab) = hallucination_vocabulary(&opts.vocabulary);
    let prompt = opts.vocabulary.join(", ");
    let pass = |carry| Pass { language: language.as_deref(), carry, prompt: &prompt, apart: false };
    let (rate, chunks) = (f64::from(AUDIO_RATE), plan.chunks.len());
    let mut segments = vec![];
    for (i, &(a, b)) in plan.chunks.iter().enumerate() {
        let started = Instant::now();
        let (start, end) = (audio.offset_s + a as f64 / rate, audio.offset_s + b as f64 / rate);
        cancel.check()?;
        let samples = wav.read(a, b)?;
        let speech = engine.speech(&samples, start);
        let speech_s = speech.as_ref().map(|spans| spans.iter().map(|(a, b)| b - a).sum::<f64>());
        let progress = |f: f32| report(TranscribeEvent::Progress((i as f32 + f) / chunks as f32));
        let (mut kept, mut drops, mut redone, mut heard_again) = (vec![], Drops::default(), false, 0);
        // A chunk without speech has nothing to recognize (the engine would only invent lines there).
        if speech_s.is_none_or(|s| s >= 1.0) {
            (kept, drops) = clean(engine.recognize(&samples, start, &pass(true), &progress)?, &names, &vocab);
            redone = needs_redo(kept.len(), drops.noise());
            if redone {
                (kept, drops) = clean(engine.recognize(&samples, start, &pass(false), &progress)?, &names, &vocab);
            }
            if let Some(spans) = &speech {
                let before = kept.len();
                kept.retain(|s| in_speech(s.start, s.end, spans));
                drops.outside_speech = before - kept.len();
                // Speech the pass left without words (a 30-s window that skipped ahead, as over a crowd's roar) is
                // heard again on its own, with some audio either side, and what it says there fills the gap.
                for gap in unheard(&kept, spans, (start, end), UNHEARD_S, SPOKEN_S) {
                    let at = |t: f64| (((t - start) * rate).max(0.0) as usize).min(samples.len());
                    let (from, to) = (at(gap.0 - AROUND_S), at(gap.1 + AROUND_S));
                    let again = Pass { apart: true, ..pass(true) };
                    let raw = engine.recognize(&samples[from..to], start + from as f64 / rate, &again, &|_| {})?;
                    let mut found = within(clean(raw, &names, &vocab).0, gap);
                    // Spoken, as the pass's own lines have to be: the gap holds some detected speech, not only speech.
                    found.retain(|s| in_speech(s.start, s.end, spans));
                    heard_again += found.len();
                    kept.extend(found);
                }
                kept.sort_by(|a, b| a.start.total_cmp(&b.start));
            }
        }
        for s in &kept {
            report(TranscribeEvent::Line { start: s.start, text: &s.text });
        }
        report(TranscribeEvent::Chunk {
            index: i,
            chunks,
            start,
            end,
            seconds: started.elapsed().as_secs_f64(),
            segments: kept.len(),
            words: kept.iter().map(|s| s.words.len()).sum(),
            drops,
            redone,
            speech_s,
            heard_again,
        });
        report(TranscribeEvent::Progress((i + 1) as f32 / chunks as f32));
        segments.extend(kept);
    }
    // Word timings can put a segment's first word a little before the previous segment's.
    segments.sort_by(|a, b| a.start.total_cmp(&b.start));
    Ok(Recognized { segments, language })
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::testutil;

    /// Hears speech from 17 to 44 s. Its pass over the chunk writes a line before 20 s and one after 40 s and nothing
    /// between; heard again on its own, that stretch has words.
    struct Skipper {
        passes: Vec<(f64, f64, bool)>,
    }

    fn line(words: &[(&str, f64)]) -> RawSegment {
        let token = |&(w, t): &(&str, f64)| RawToken { text: format!(" {w}"), start: t, end: t + 0.4, p: 0.9 };
        RawSegment { tokens: words.iter().map(token).collect(), no_speech: 0.0, mean_logprob: -0.1 }
    }

    impl Engine for Skipper {
        fn languages(&mut self, _: &[f32]) -> Result<Vec<(String, f32)>> {
            Ok(vec![("en".into(), 1.0)])
        }

        fn speech(&mut self, _: &[f32], offset_s: f64) -> Option<Vec<(f64, f64)>> {
            Some(vec![(offset_s + 17.0, offset_s + 44.0)])
        }

        fn recognize(
            &mut self,
            samples: &[f32],
            offset_s: f64,
            pass: &Pass<'_>,
            _: &dyn Fn(f32),
        ) -> Result<Vec<RawSegment>> {
            let len = samples.len() as f64 / f64::from(AUDIO_RATE);
            self.passes.push((offset_s, offset_s + len, pass.apart));
            Ok(if len > 50.0 {
                vec![line(&[("second", 18.0), ("and", 18.5), ("goal", 19.0)]), line(&[("so", 41.0), ("this", 41.5)])]
            } else {
                // The stretch and the audio either side: the line before it is heard again too.
                vec![line(&[("goal", 19.0), ("touchdown", 25.0), ("pass", 25.5)])]
            })
        }
    }

    #[test]
    fn speech_left_without_words_is_heard_again() {
        let dir = testutil::scratch_dir("speech_unheard");
        let path = dir.join("a.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: AUDIO_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut wav = hound::WavWriter::create(&path, spec).unwrap();
        (0..60 * AUDIO_RATE).for_each(|_| wav.write_sample(0i16).unwrap());
        wav.finalize().unwrap();
        let mut engine = Skipper { passes: vec![] };
        let opts = TranscribeOptions { language: Some("en".into()), ..Default::default() };
        let again = Mutex::new(None);
        let report = |e: TranscribeEvent<'_>| {
            if let TranscribeEvent::Chunk { heard_again, .. } = e {
                *again.lock().unwrap() = Some(heard_again);
            }
        };
        let audio = AudioInput { path, offset_s: 0.0 };
        let got = transcribe(&mut engine, &audio, &opts, &report, &CancelToken::new()).unwrap();
        let lines: Vec<&str> = got.segments.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(lines, ["second and goal", "touchdown pass", "so this"]);
        // The gap (19.4-41 s) was heard with 5 s either side, once, apart from the pass over the chunk; the chunk's
        // record counts the line it gave.
        assert_eq!(engine.passes.len(), 2);
        let (from, to, apart) = engine.passes[1];
        assert!((from - 14.4).abs() < 0.01 && (to - 46.0).abs() < 0.01 && apart, "{:?}", engine.passes);
        assert!(!engine.passes[0].2);
        assert_eq!(*again.lock().unwrap(), Some(1));
    }
}
