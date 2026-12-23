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

use std::time::Instant;

pub use cleanup::{Drops, RawSegment, RawToken};
#[cfg(feature = "whisper")]
pub use whisper::WhisperTranscriber;
#[cfg(feature = "cuda")]
pub use whisper::release_gpu;

use self::audio::Audio;
use self::cleanup::{clean, hallucination_vocabulary, in_speech, needs_redo};
use crate::cancel::CancelToken;
use crate::media::AUDIO_RATE;
use crate::transcript::{AudioInput, Segment, TranscribeEvent, TranscribeOptions};
use crate::{Error, Result};

/// Chunk length and how far from each mark a cut may move to a quiet point, seconds.
const CHUNK_S: f64 = 600.0;
const SEARCH_S: f64 = 10.0;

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
    let pass = |carry| Pass { language: language.as_deref(), carry, prompt: &prompt };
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
        let (mut kept, mut drops, mut redone) = (vec![], Drops::default(), false);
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
        });
        report(TranscribeEvent::Progress((i + 1) as f32 / chunks as f32));
        segments.extend(kept);
    }
    // Word timings can put a segment's first word a little before the previous segment's.
    segments.sort_by(|a, b| a.start.total_cmp(&b.start));
    Ok(Recognized { segments, language })
}
