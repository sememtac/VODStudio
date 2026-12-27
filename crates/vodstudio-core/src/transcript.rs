//! Transcripts with word timings, the transcription seam, and transcript export (SRT, VTT, TXT, JSON).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::cancel::CancelToken;
use crate::moments::Span;
use crate::{Error, Result};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Word {
    /// Seconds from the start of the media file.
    pub start: f64,
    pub end: f64,
    /// Also read as `word`, the key faster-whisper and WhisperX use.
    #[serde(alias = "word")]
    pub text: String,
    /// Recognizer confidence, 0-1.
    #[serde(default)]
    pub prob: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default)]
    pub words: Vec<Word>,
    /// Set only when diarization ran; otherwise speakers are unknown.
    #[serde(default)]
    pub speaker: Option<String>,
}

/// `format` of the transcripts VODStudio writes.
pub const TRANSCRIPT_FORMAT: &str = "vodstudio-transcript";
/// The `version` this build writes and reads.
pub const TRANSCRIPT_VERSION: u32 = 1;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Transcript {
    /// `vodstudio-transcript` in files VODStudio writes; empty in other recognizers' files.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub format: String,
    #[serde(default)]
    pub version: u32,
    /// Recognizer and model that produced it, e.g. "whisper.cpp large-v3-turbo".
    #[serde(default)]
    pub model: String,
    /// The spoken language: as asked, or as detected.
    #[serde(default)]
    pub language: Option<String>,
    /// How it was made, so a later run can tell whether it answers its settings; `None` for transcripts made
    /// elsewhere (and before VODStudio recorded it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Provenance>,
    pub segments: Vec<Segment>,
}

/// How a transcript was made.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    /// Recognizer, e.g. "whisper.cpp".
    pub engine: String,
    /// Speech model id, e.g. "large-v3-turbo".
    pub model: String,
    /// The language asked for; `None` = detected.
    pub language: Option<String>,
    /// Lines checked against voice activity detection.
    pub vad: bool,
    /// Names and words the recognizer was told to expect: its prompt, and what cleanup drops when a quiet line is
    /// only them. Transcripts from before it was kept have none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vocabulary: Vec<String>,
}

/// 16 kHz mono audio extracted from a VOD (or a window of it).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioInput {
    pub path: PathBuf,
    /// Offset of the audio file within the VOD, so word times stay in VOD time.
    pub offset_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(default)]
pub struct TranscribeOptions {
    /// Model id from the model manager, e.g. "large-v3-turbo".
    pub model: String,
    /// Spoken language ("en", "de", ...); `None` = detected.
    pub language: Option<String>,
    /// Names and jargon the recognizer should expect (streamer, friends, game terms).
    pub vocabulary: Vec<String>,
    pub use_gpu: bool,
}

impl Default for TranscribeOptions {
    /// `small` on CPU builds, `large-v3-turbo` when built for a GPU; language detected.
    fn default() -> Self {
        let model = if cfg!(feature = "cuda") { "large-v3-turbo" } else { "small" };
        Self { model: model.into(), language: None, vocabulary: vec![], use_gpu: true }
    }
}

/// What a recognizer reports while it works.
#[derive(Debug, Clone, Copy)]
pub enum TranscribeEvent<'a> {
    /// The model is loaded, which took `seconds`; `vad_failed`: why voice activity detection's model didn't load.
    Loaded { seconds: f64, vad_failed: Option<&'a str> },
    /// 0-1 over all of the audio.
    Progress(f32),
    /// A recognized line, cleaned up, in VOD time (whisper.cpp: a chunk's lines once the chunk is done).
    Line { start: f64, text: &'a str },
    /// The language heard, when it wasn't given: detected once, from `probes` stretches across the audio.
    Language { code: &'a str, confidence: f32, probes: usize },
    /// A chunk of the audio is done.
    Chunk {
        index: usize,
        chunks: usize,
        start: f64,
        end: f64,
        seconds: f64,
        segments: usize,
        words: usize,
        /// Lines dropped, by the filter that dropped them.
        drops: crate::speech::Drops,
        /// Recognized a second time, each window on its own, because the first pass went wrong.
        redone: bool,
        /// Seconds of speech voice activity detection found in the chunk (`None`: no detection); under a second
        /// and the chunk was skipped.
        speech_s: Option<f64>,
        /// Lines found on a second listen to detected speech the pass left without words.
        heard_again: usize,
    },
}

/// A speech recognizer. The first implementation wraps whisper.cpp (whisper-rs).
pub trait Transcriber: Send + Sync {
    fn name(&self) -> &str;
    /// `report` gets progress, lines and chunk summaries (from other threads too); `cancel` stops it between (or
    /// inside) chunks with `Error::Cancelled`.
    fn transcribe(
        &self,
        audio: &AudioInput,
        opts: &TranscribeOptions,
        report: &(dyn Fn(TranscribeEvent<'_>) + Sync),
        cancel: &CancelToken,
    ) -> Result<Transcript>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(rename_all = "lowercase")]
pub enum TranscriptFormat {
    Srt,
    Vtt,
    Txt,
    Json,
}

impl Transcript {
    /// The lines that start within `span` (VOD time): a transcript of the whole VOD cut to a segment.
    pub fn within(&self, span: Span) -> Self {
        let segments = self.segments.iter().filter(|s| s.start >= span.start && s.start < span.end).cloned().collect();
        Self {
            format: self.format.clone(),
            version: self.version,
            model: self.model.clone(),
            language: self.language.clone(),
            provenance: self.provenance.clone(),
            segments,
        }
    }

    /// Reads a transcript JSON file: VODStudio's own, or another recognizer's with the same shape (segments with
    /// start, end, text and optional word timings). Unknown fields are ignored.
    /// Reads a transcript (VODStudio's, or another recognizer's with word timings) and checks it.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|source| Error::Io { path: path.into(), source })?;
        let bad = |message: String| Error::Parse { path: path.into(), message };
        let t: Self = serde_json::from_str(&text).map_err(|e| bad(e.to_string()))?;
        if t.format == TRANSCRIPT_FORMAT && t.version > TRANSCRIPT_VERSION {
            return Err(bad(format!("transcript version {} needs a newer VODStudio", t.version)));
        }
        t.validate().map_err(bad)?;
        Ok(t)
    }

    /// Checks what everything after transcription relies on: times finite and not negative, every span's end
    /// after its start, segments in time order and words inside their segment (each within 1 s: recognizers'
    /// timings overrun a little). The error names the first bad segment.
    pub fn validate(&self) -> std::result::Result<(), String> {
        let time = |t: f64| t.is_finite() && t >= 0.0;
        let mut last = 0.0f64;
        for (i, s) in self.segments.iter().enumerate() {
            if !time(s.start) || !time(s.end) || s.end < s.start {
                return Err(format!("segment {i}: times {}-{}", s.start, s.end));
            }
            if s.start < last - 1.0 {
                return Err(format!("segment {i} starts at {} s, before segment {} ({last} s)", s.start, i - 1));
            }
            last = last.max(s.start);
            for (k, w) in s.words.iter().enumerate() {
                if !time(w.start) || !time(w.end) || w.end < w.start || w.start < s.start - 1.0 || w.end > s.end + 1.0 {
                    return Err(format!(
                        "segment {i}, word {k}: times {}-{} outside {}-{}",
                        w.start, w.end, s.start, s.end
                    ));
                }
            }
        }
        Ok(())
    }

    /// Whether this transcript answers a run's speech settings: made with the same speech model and vocabulary (in
    /// any order), in the language asked for (any, when it's to be detected). Transcripts made elsewhere answer any
    /// settings.
    pub fn answers(&self, opts: &TranscribeOptions) -> bool {
        fn words(v: &[String]) -> Vec<&str> {
            let mut w: Vec<&str> = v.iter().map(|w| w.trim()).filter(|w| !w.is_empty()).collect();
            w.sort_unstable();
            w.dedup();
            w
        }
        self.provenance.as_ref().is_none_or(|s| {
            s.model == opts.model
                && words(&s.vocabulary) == words(&opts.vocabulary)
                && opts
                    .language
                    .as_ref()
                    .is_none_or(|l| s.language.as_ref() == Some(l) || self.language.as_ref() == Some(l))
        })
    }

    pub fn export(&self, format: TranscriptFormat) -> Result<String> {
        Ok(match format {
            TranscriptFormat::Srt => self.to_srt(),
            TranscriptFormat::Vtt => self.to_vtt(),
            TranscriptFormat::Txt => self.to_txt(),
            TranscriptFormat::Json => serde_json::to_string_pretty(&Self {
                format: TRANSCRIPT_FORMAT.into(),
                version: TRANSCRIPT_VERSION,
                ..self.clone()
            })?,
        })
    }

    fn to_srt(&self) -> String {
        let mut out = String::new();
        for (i, s) in self.segments.iter().enumerate() {
            let _ = write!(out, "{}\n{} --> {}\n{}\n\n", i + 1, stamp(s.start, ','), stamp(s.end, ','), s.text.trim());
        }
        out
    }

    fn to_vtt(&self) -> String {
        let mut out = String::from("WEBVTT\n\n");
        for s in &self.segments {
            let _ = write!(out, "{} --> {}\n{}\n\n", stamp(s.start, '.'), stamp(s.end, '.'), s.text.trim());
        }
        out
    }

    /// One line per segment with its start time, the format people skim and paste into notes.
    fn to_txt(&self) -> String {
        let mut out = String::new();
        for s in &self.segments {
            let t = s.start.max(0.0) as u64;
            let _ = writeln!(out, "[{}:{:02}:{:02}] {}", t / 3600, t / 60 % 60, t % 60, s.text.trim());
        }
        out
    }
}

/// hh:mm:ss,mmm (SRT) or hh:mm:ss.mmm (VTT).
fn stamp(seconds: f64, sep: char) -> String {
    let ms = (seconds.max(0.0) * 1000.0).round() as u64;
    format!("{:02}:{:02}:{:02}{sep}{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Transcript {
        Transcript {
            model: "test".into(),
            language: Some("en".into()),
            segments: vec![
                Segment {
                    start: 0.5,
                    end: 2.25,
                    text: " We won't fall off the bridge, right? ".into(),
                    words: vec![],
                    speaker: None,
                },
                Segment {
                    start: 3661.0,
                    end: 3662.999,
                    text: "We fell off the bridge.".into(),
                    words: vec![],
                    speaker: None,
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn validation_names_the_first_bad_segment() {
        let seg = |start: f64, end: f64| Segment {
            start,
            end,
            text: "a b".into(),
            words: vec![
                Word { start, end: start + 0.2, text: "a".into(), prob: 0.9 },
                Word { start: end - 0.2, end, text: "b".into(), prob: 0.9 },
            ],
            speaker: None,
        };
        let mut t = Transcript { segments: vec![seg(1.0, 2.0), seg(3.0, 4.0)], ..Default::default() };
        t.validate().unwrap();
        t.segments[1].end = f64::NAN;
        assert!(t.validate().unwrap_err().starts_with("segment 1: times"));
        t.segments[1] = seg(3.0, 4.0);
        t.segments[1].words[0].start = 0.5;
        assert!(t.validate().unwrap_err().starts_with("segment 1, word 0"));
        t.segments.swap(0, 1);
        t.segments[0] = seg(3.0, 4.0);
        assert!(t.validate().unwrap_err().contains("before segment 0"));
    }

    #[test]
    fn a_transcript_answers_the_settings_it_was_made_with() {
        let source = Provenance {
            engine: "whisper.cpp".into(),
            model: "small".into(),
            language: None,
            vad: true,
            vocabulary: vec![],
        };
        let t = Transcript { language: Some("en".into()), provenance: Some(source.clone()), ..Default::default() };
        let opts = |model: &str, language: Option<&str>| TranscribeOptions {
            model: model.into(),
            language: language.map(Into::into),
            ..TranscribeOptions::default()
        };
        assert!(t.answers(&opts("small", None)));
        assert!(t.answers(&opts("small", Some("en"))), "detected English answers English");
        assert!(!t.answers(&opts("small", Some("de"))));
        assert!(!t.answers(&opts("large-v3-turbo", None)));
        assert!(Transcript::default().answers(&opts("large-v3-turbo", Some("de"))), "made elsewhere: any settings");

        // The names it was told to expect, in any order.
        let names = |words: &[&str]| TranscribeOptions {
            model: "small".into(),
            vocabulary: words.iter().map(|w| w.to_string()).collect(),
            ..TranscribeOptions::default()
        };
        let named = Provenance { vocabulary: vec!["Sam Rivers".into(), "Alex".into()], ..source };
        let named = Transcript { provenance: Some(named), ..Default::default() };
        assert!(named.answers(&names(&["Alex", " Sam Rivers"])));
        assert!(!named.answers(&names(&["Alex"])));
        assert!(!named.answers(&names(&[])));
        assert!(!t.answers(&names(&["Alex"])), "made without names: not for a run that has some");
        // Kept before the vocabulary was: none.
        let old: Provenance =
            serde_json::from_str(r#"{"engine":"whisper.cpp","model":"small","language":null,"vad":true}"#).unwrap();
        assert!(old.vocabulary.is_empty());
        assert!(!serde_json::to_string(&old).unwrap().contains("vocabulary"));
    }

    #[test]
    fn srt_numbering_and_times() {
        let srt = sample().export(TranscriptFormat::Srt).unwrap();
        assert!(srt.starts_with("1\n00:00:00,500 --> 00:00:02,250\nWe won't fall off the bridge, right?\n\n2\n"));
        assert!(srt.contains("01:01:01,000 --> 01:01:02,999"));
    }

    #[test]
    fn vtt_header_and_dot_separator() {
        let vtt = sample().export(TranscriptFormat::Vtt).unwrap();
        assert!(vtt.starts_with("WEBVTT\n\n00:00:00.500 --> 00:00:02.250\n"));
    }

    #[test]
    fn txt_lines() {
        assert_eq!(
            sample().export(TranscriptFormat::Txt).unwrap(),
            "[0:00:00] We won't fall off the bridge, right?\n[1:01:01] We fell off the bridge.\n"
        );
    }

    #[test]
    fn reads_words_keyed_word_and_ignores_unknown_fields() {
        let json = r#"{
            "source": "elsewhere.mp4", "model": "some recognizer", "time_base": "seconds",
            "segments": [
                {"id": 0, "start": 1.0, "end": 2.5, "text": " Hello there.", "speaker": null, "avg_logprob": -0.2,
                 "flags": [], "words": [{"start": 1.0, "end": 1.4, "word": "Hello", "prob": 0.9},
                                        {"start": 1.5, "end": 2.5, "word": "there.", "prob": 0.8}]},
                {"start": 3.0, "end": 4.0, "text": "No word timings."}
            ]
        }"#;
        let t: Transcript = serde_json::from_str(json).unwrap();
        assert_eq!(t.model, "some recognizer");
        assert_eq!(t.segments.len(), 2);
        let words: Vec<_> = t.segments[0].words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(words, ["Hello", "there."]);
        assert!(t.segments[1].words.is_empty());
        // Written back in VODStudio's own shape.
        assert!(serde_json::to_string(&t).unwrap().contains(r#""text":"Hello""#));
    }

    #[test]
    fn load_reports_the_path() {
        let dir = crate::testutil::scratch_dir("transcript_load");
        let missing = dir.join("missing.json");
        assert!(matches!(Transcript::load(&missing), Err(Error::Io { path, .. }) if path == missing));
        let bad = dir.join("bad.json");
        std::fs::write(&bad, "{\"segments\": 3}").unwrap();
        let err = Transcript::load(&bad).unwrap_err();
        assert!(matches!(&err, Error::Parse { path, .. } if *path == bad));
        assert!(err.to_string().contains("bad.json"));
    }

    #[test]
    fn json_round_trip() {
        let t = sample();
        let back: Transcript = serde_json::from_str(&t.export(TranscriptFormat::Json).unwrap()).unwrap();
        // VODStudio's own files say what they are.
        assert_eq!(back, Transcript { format: TRANSCRIPT_FORMAT.into(), version: TRANSCRIPT_VERSION, ..t });
    }
}
