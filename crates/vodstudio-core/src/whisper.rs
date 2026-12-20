//! Speech recognition with whisper.cpp (`whisper-rs`, cargo feature `whisper`; `cuda` adds the GPU). Long audio
//! is recognized in 10-minute chunks cut at the quietest point near each mark (bounded memory, steady
//! progress), and the usual recognizer inventions (repetition loops, the user's names "heard" in silence) are
//! cleaned up afterwards. Voice activity detection is not wired in yet: whisper.cpp applies it only in
//! `whisper_full`, which `whisper-rs` doesn't call, so it needs the standalone VAD and a time map.

use std::collections::HashSet;

use crate::select::normalise;
use crate::transcript::{Segment, Word};

/// A recognizer token, seconds from the start of the audio.
#[derive(Debug, Clone, PartialEq)]
pub struct RawToken {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub p: f32,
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

/// Words the recognizer likes to invent in silence when they are in its prompt: the user's vocabulary, plus
/// the classic "thank you".
pub fn hallucination_vocabulary(vocabulary: &[String]) -> (HashSet<String>, HashSet<String>) {
    let names: HashSet<String> = vocabulary.iter().flat_map(|v| normalise(v)).collect();
    let mut all = names.clone();
    all.extend(["thank", "thanks", "you"].map(String::from));
    (names, all)
}

/// A segment that is most likely invented: 4+ words that are 80% vocabulary with 2+ different names in them
/// (the prompt leaking out in a quiet stretch), a loop of 10 or more, or quiet with low confidence.
pub fn looks_invented(
    words: &[Word],
    names: &HashSet<String>,
    vocab: &HashSet<String>,
    longest_run: usize,
    no_speech: f32,
    mean_logprob: f32,
) -> bool {
    let toks: Vec<String> = words.iter().flat_map(|w| normalise(&w.text)).collect();
    let in_vocab = toks.iter().filter(|t| vocab.contains(*t)).count();
    let distinct_names: HashSet<&String> = toks.iter().filter(|t| names.contains(*t)).collect();
    (toks.len() >= 4 && in_vocab * 5 >= toks.len() * 4 && distinct_names.len() >= 2)
        || longest_run >= 10
        || (no_speech > 0.6 && mean_logprob < -0.8)
}

/// A segment from recognized tokens, cleaned up; `None` when it's empty or looks invented.
pub fn clean_segment(
    tokens: &[RawToken],
    names: &HashSet<String>,
    vocab: &HashSet<String>,
    no_speech: f32,
    mean_logprob: f32,
) -> Option<Segment> {
    let (words, longest) = collapse_loops(words_from_tokens(tokens));
    if words.is_empty() || looks_invented(&words, names, vocab, longest, no_speech, mean_logprob) {
        return None;
    }
    let text = words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
    Some(Segment { start: words[0].start, end: words[words.len() - 1].end, text, words, speaker: None })
}

/// Sample ranges for recognizing long audio piecewise: about every `chunk_s`, each cut moved to the quietest
/// 10 ms within `search_s` of the mark, so a cut rarely splits a word.
pub fn chunk_bounds(samples: &[f32], rate: u32, chunk_s: f64, search_s: f64) -> Vec<(usize, usize)> {
    let (rate, n) = (rate as usize, samples.len());
    let (chunk, search, frame) = ((chunk_s * rate as f64) as usize, (search_s * rate as f64) as usize, rate / 100);
    let mut bounds = vec![];
    let mut start = 0;
    while n - start > chunk + search {
        let mark = start + chunk;
        let (lo, hi) = (mark - search, (mark + search).min(n - frame));
        let energy = |a: usize| samples[a..a + frame].iter().map(|x| x * x).sum::<f32>();
        let cut = (lo..hi).step_by(frame.max(1)).min_by(|&a, &b| energy(a).total_cmp(&energy(b))).unwrap_or(mark);
        bounds.push((start, cut));
        start = cut;
    }
    if start < n {
        bounds.push((start, n));
    }
    bounds
}

#[cfg(feature = "whisper")]
pub use engine::WhisperTranscriber;

#[cfg(feature = "whisper")]
mod engine {
    use std::ffi::{c_int, c_void};
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;

    use whisper_rs::whisper_rs_sys::{whisper_context, whisper_state};
    use whisper_rs::{
        DtwMode, DtwModelPreset, DtwParameters, FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters,
    };

    use super::{RawToken, chunk_bounds, clean_segment, hallucination_vocabulary};
    use crate::cancel::CancelToken;
    use crate::media::AUDIO_RATE;
    use crate::transcript::{AudioInput, TranscribeEvent, TranscribeOptions, Transcriber, Transcript};
    use crate::{Error, Result};

    pub struct WhisperTranscriber {
        ctx: WhisperContext,
        model_id: String,
        threads: i32,
    }

    /// whisper.cpp's abort callback: `user_data` points at the run's cancel flag.
    unsafe extern "C" fn stop_requested(user_data: *mut c_void) -> bool {
        // SAFETY: set up in `transcribe` to point at an `AtomicBool` that outlives the call.
        unsafe { (*(user_data as *const AtomicBool)).load(Ordering::Relaxed) }
    }

    /// Where the chunk being recognized sits, and who to tell.
    struct ChunkProgress<'a> {
        index: usize,
        chunks: usize,
        report: &'a (dyn Fn(TranscribeEvent<'_>) + Sync),
    }

    /// whisper.cpp's progress callback (percent of the chunk): `user_data` points at a `ChunkProgress`. Not
    /// whisper-rs's safe wrapper: it wants a `'static` closure and leaks it. (Its new-segment callback, which
    /// would give lines as they're recognized, is unreliable with DTW word timing.)
    unsafe extern "C" fn chunk_progress(
        _: *mut whisper_context,
        _: *mut whisper_state,
        percent: c_int,
        user_data: *mut c_void,
    ) {
        // SAFETY: set up in `transcribe` to point at a `ChunkProgress` that outlives the call.
        let at = unsafe { &*(user_data as *const ChunkProgress<'_>) };
        let done = (at.index as f32 + percent.clamp(0, 100) as f32 / 100.0) / at.chunks as f32;
        (at.report)(TranscribeEvent::Progress(done));
    }

    fn fail(message: impl std::fmt::Display) -> Error {
        Error::Tool { tool: "whisper".into(), message: message.to_string() }
    }

    /// Word timing from the model's cross-attention (DTW) where whisper.cpp knows the model's alignment heads.
    fn dtw_preset(model_id: &str) -> Option<DtwModelPreset> {
        let base = model_id.split("-q").next().unwrap_or(model_id);
        Some(match base {
            "tiny" => DtwModelPreset::Tiny,
            "base" => DtwModelPreset::Base,
            "small" => DtwModelPreset::Small,
            "medium" => DtwModelPreset::Medium,
            "large-v3-turbo" => DtwModelPreset::LargeV3Turbo,
            _ => return None,
        })
    }

    impl WhisperTranscriber {
        /// Loads a model file (`model_id` picks the word-timing preset).
        pub fn new(model: &Path, model_id: &str, use_gpu: bool) -> Result<Self> {
            // whisper.cpp and ggml log to stderr by default; route them into whisper-rs (which drops them).
            whisper_rs::install_logging_hooks();
            let mut params = WhisperContextParameters::default();
            params.use_gpu(use_gpu);
            if let Some(preset) = dtw_preset(model_id) {
                params.dtw_parameters(DtwParameters {
                    mode: DtwMode::ModelPreset { model_preset: preset },
                    ..Default::default()
                });
            }
            let path = model.to_str().ok_or_else(|| fail(format!("model path is not UTF-8: {}", model.display())))?;
            let ctx =
                WhisperContext::new_with_params(path, params).map_err(|e| fail(format!("loading {path}: {e}")))?;
            let threads =
                std::thread::available_parallelism().map_or(4, |n| n.get().saturating_sub(1).clamp(1, 16)) as i32;
            Ok(Self { ctx, model_id: model_id.into(), threads })
        }
    }

    impl Transcriber for WhisperTranscriber {
        fn name(&self) -> &str {
            "whisper.cpp"
        }

        fn transcribe(
            &self,
            audio: &AudioInput,
            opts: &TranscribeOptions,
            report: &(dyn Fn(TranscribeEvent<'_>) + Sync),
            cancel: &CancelToken,
        ) -> Result<Transcript> {
            let bad = |e: hound::Error| Error::Parse { path: audio.path.clone(), message: e.to_string() };
            let reader = hound::WavReader::open(&audio.path).map_err(bad)?;
            let spec = reader.spec();
            if spec.sample_rate != AUDIO_RATE || spec.channels != 1 || spec.bits_per_sample != 16 {
                return Err(fail(format!("{} is not 16 kHz mono 16-bit audio", audio.path.display())));
            }
            let samples: Vec<f32> =
                reader.into_samples::<i16>().map_while(|s| s.ok()).map(|s| f32::from(s) / 32768.0).collect();
            let chunks = chunk_bounds(&samples, AUDIO_RATE, 600.0, 10.0);
            let (names, vocab) = hallucination_vocabulary(&opts.vocabulary);
            let prompt = opts.vocabulary.join(", ");
            let mut state = self.ctx.create_state().map_err(fail)?;
            let eot = self.ctx.token_eot();
            let mut segments = vec![];
            for (i, &(a, b)) in chunks.iter().enumerate() {
                // Beam search: on stream audio it keeps clearly more of the speech than greedy decoding.
                let mut params = FullParams::new(SamplingStrategy::BeamSearch { beam_size: 5, patience: -1.0 });
                params.set_language(Some(opts.language.as_deref().unwrap_or("auto")));
                params.set_n_threads(self.threads);
                // Each window on its own: carrying text over is how recognizers fall into loops.
                params.set_no_context(true);
                params.set_token_timestamps(true);
                params.set_print_progress(false);
                params.set_print_realtime(false);
                params.set_print_timestamps(false);
                params.set_print_special(false);
                params.set_suppress_nst(true);
                if !prompt.is_empty() {
                    params.set_initial_prompt(&prompt);
                }
                cancel.check()?;
                // whisper.cpp asks before each computation whether to stop. Not `set_abort_callback_safe`: in
                // whisper-rs 0.16 its trampoline casts the boxed closure to the wrong type and aborts at once.
                let flag = cancel.flag();
                let at_chunk = ChunkProgress { index: i, chunks: chunks.len(), report };
                // SAFETY: the callbacks only read what `flag` (an Arc) and `at_chunk` point at, and both outlive
                // `full`, their only caller.
                unsafe {
                    params.set_abort_callback(Some(stop_requested));
                    params.set_abort_callback_user_data(Arc::as_ptr(&flag) as *mut c_void);
                    params.set_progress_callback(Some(chunk_progress));
                    params.set_progress_callback_user_data(&at_chunk as *const ChunkProgress<'_> as *mut c_void);
                }
                let started = Instant::now();
                if let Err(e) = state.full(params, &samples[a..b]) {
                    return Err(if cancel.is_cancelled() { Error::Cancelled } else { fail(e) });
                }
                let offset = audio.offset_s + a as f64 / f64::from(AUDIO_RATE);
                // Timestamps can run a little past the audio; a word can't.
                let chunk_end = offset + (b - a) as f64 / f64::from(AUDIO_RATE);
                let at = |centis: i64| (offset + centis as f64 / 100.0).clamp(offset, chunk_end);
                let (before, mut dropped) = (segments.len(), 0);
                for seg in state.as_iter() {
                    let mut tokens = vec![];
                    let mut logprob = 0.0f32;
                    for k in 0..seg.n_tokens() {
                        let Some(tok) = seg.get_token(k) else { continue };
                        let data = tok.token_data();
                        if data.id >= eot {
                            continue; // end of text, timestamps and other special tokens
                        }
                        let text = tok.to_str_lossy().map(|t| t.into_owned()).unwrap_or_default();
                        let t0 = if data.t_dtw >= 0 { data.t_dtw } else { data.t0 };
                        tokens.push(RawToken { text, start: at(t0), end: at(data.t1.max(t0)), p: data.p });
                        logprob += data.plog;
                    }
                    let mean_logprob = if tokens.is_empty() { 0.0 } else { logprob / tokens.len() as f32 };
                    match clean_segment(&tokens, &names, &vocab, seg.no_speech_probability(), mean_logprob) {
                        Some(s) => segments.push(s),
                        None if !tokens.is_empty() => dropped += 1,
                        None => {}
                    }
                }
                let new = &segments[before..];
                for s in new {
                    report(TranscribeEvent::Line { start: s.start, text: &s.text });
                }
                report(TranscribeEvent::Chunk {
                    index: i,
                    chunks: chunks.len(),
                    start: offset,
                    end: chunk_end,
                    seconds: started.elapsed().as_secs_f64(),
                    segments: new.len(),
                    words: new.iter().map(|s| s.words.len()).sum(),
                    dropped,
                });
                report(TranscribeEvent::Progress((i + 1) as f32 / chunks.len() as f32));
            }
            Ok(Transcript {
                model: format!("whisper.cpp {}", self.model_id),
                language: opts.language.clone(),
                segments,
            })
        }
    }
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
    fn spots_invented_segments() {
        let (names, vocab) = hallucination_vocabulary(&["Alex".into(), "Sam Rivers".into()]);
        let quiet_names = words(&["Thank", "you", "Alex,", "Sam."]);
        assert!(looks_invented(&quiet_names, &names, &vocab, 1, 0.1, -0.2));
        let speech = words(&["Alex", "and", "Sam", "fell", "off", "the", "bridge"]);
        assert!(!looks_invented(&speech, &names, &vocab, 1, 0.1, -0.2));
        assert!(looks_invented(&speech, &names, &vocab, 12, 0.1, -0.2), "a long loop");
        assert!(looks_invented(&speech, &names, &vocab, 1, 0.8, -1.0), "quiet and unsure");
        let toks: Vec<RawToken> = [" Thank", " you", " Alex", " Sam"]
            .iter()
            .enumerate()
            .map(|(i, t)| tok(t, i as f64, i as f64 + 0.4))
            .collect();
        assert!(clean_segment(&toks, &names, &vocab, 0.1, -0.2).is_none());
        let seg = clean_segment(&toks[..2], &names, &vocab, 0.1, -0.2).unwrap();
        assert_eq!((seg.text.as_str(), seg.start, seg.end), ("Thank you", 0.0, 1.4));
    }

    #[test]
    fn chunks_cut_in_quiet_spots() {
        // 25 s of noise at a 100 Hz "sample rate", quiet at 9.5 s and 20 s; chunks of about 10 s, search 1 s.
        let mut samples: Vec<f32> = (0..2500).map(|i| if i % 2 == 0 { 0.5 } else { -0.5 }).collect();
        samples[950] = 0.0;
        samples[2000..2010].fill(0.0);
        let bounds = chunk_bounds(&samples, 100, 10.0, 1.0);
        assert_eq!(bounds, [(0, 950), (950, 2000), (2000, 2500)]);
        assert_eq!(chunk_bounds(&samples[..500], 100, 10.0, 1.0), [(0, 500)]);
    }

    /// Reads `VODSTUDIO_TEST_MEDIA` and a speech model already in `VODSTUDIO_MODELS` (tests never download);
    /// skipped without them.
    #[cfg(feature = "whisper")]
    #[test]
    fn transcribes_test_media() {
        use crate::media::MediaTools;
        use crate::models::{installed, models_dir, whisper_model};
        use crate::moments::Span;
        use crate::testutil;
        use crate::transcript::{AudioInput, TranscribeEvent, TranscribeOptions, Transcriber};

        let Some(vod) = testutil::test_media() else { return };
        let dir = models_dir();
        let found = ["small-q5_1", "small", "base", "tiny"]
            .iter()
            .find_map(|id| whisper_model(id).ok().and_then(|m| installed(&dir, m).map(|p| (m, p))));
        let Some((model, path)) = found else {
            eprintln!("skipped: no speech model in {} (run `vodstudio transcribe` once)", dir.display());
            return;
        };
        let tools = MediaTools::default();
        let info = tools.probe(&vod).unwrap();
        let wav = testutil::scratch_dir("whisper_media").join("audio.wav");
        tools
            .extract_audio(&info, &wav, Some(Span { start: 600.0, end: 660.0 }), &|_| (), &Default::default())
            .unwrap();
        let recognizer = WhisperTranscriber::new(&path, model.id, false).unwrap();
        let opts = TranscribeOptions { model: model.id.into(), language: None, vocabulary: vec![], use_gpu: false };
        let audio = AudioInput { path: wav, offset_s: 600.0 };
        let seen = std::sync::Mutex::new((0usize, 0usize, 0.0f32));
        let report = |e: TranscribeEvent<'_>| {
            let mut s = seen.lock().unwrap();
            match e {
                TranscribeEvent::Line { .. } => s.0 += 1,
                TranscribeEvent::Chunk { chunks, .. } => s.1 = chunks,
                TranscribeEvent::Progress(f) => s.2 = s.2.max(f),
            }
        };
        let t = recognizer.transcribe(&audio, &opts, &report, &Default::default()).unwrap();
        let (lines, chunks, done) = *seen.lock().unwrap();
        assert_eq!((lines, chunks, done), (t.segments.len(), 1, 1.0));
        let words: Vec<&Word> = t.segments.iter().flat_map(|s| &s.words).collect();
        assert!(words.len() >= 20, "{} words in a minute of stream", words.len());
        assert!(words.iter().all(|w| w.start >= 599.5 && w.end <= 660.5 && w.end >= w.start), "times in VOD time");
        assert!(words.windows(2).all(|p| p[1].start >= p[0].start - 0.5), "words in order");

        // Cancelled half a second in: the minute is one chunk, so only whisper.cpp's abort callback can stop it,
        // and it must, well before the whole minute would have taken.
        let full = std::time::Instant::now();
        recognizer.transcribe(&audio, &opts, &|_| (), &Default::default()).unwrap();
        let whole = full.elapsed();
        let cancel = crate::cancel::CancelToken::new();
        let stop = cancel.clone();
        let canceller = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(500));
            stop.cancel();
        });
        let started = std::time::Instant::now();
        let err = recognizer.transcribe(&audio, &opts, &|_| (), &cancel).unwrap_err();
        canceller.join().unwrap();
        assert!(matches!(err, crate::Error::Cancelled), "{err}");
        assert!(
            started.elapsed() < whole / 2 + std::time::Duration::from_millis(500),
            "{:?} of {whole:?}",
            started.elapsed()
        );
    }
}
