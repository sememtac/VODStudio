//! whisper.cpp (`whisper-rs`) as the stages' [`Engine`], with Silero voice activity detection through it.

use std::ffi::{c_int, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use whisper_rs::whisper_rs_sys::{whisper_context, whisper_state};
use whisper_rs::{
    DtwMode, DtwModelPreset, DtwParameters, FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters,
    WhisperState, WhisperVadContext, WhisperVadContextParams, WhisperVadParams,
};

use super::{Engine, Pass, RawSegment, RawToken, WordTiming};
use crate::cancel::CancelToken;
use crate::media::AUDIO_RATE;
use crate::transcript::{
    AudioInput, Provenance, TRANSCRIPT_FORMAT, TRANSCRIPT_VERSION, TranscribeEvent, TranscribeOptions, Transcriber,
    Transcript,
};
use crate::{Error, Result};

pub struct WhisperTranscriber {
    ctx: WhisperContext,
    model_id: String,
    threads: i32,
    /// Voice activity detection (Silero), when loaded.
    vad: Option<Mutex<WhisperVadContext>>,
    /// Counted among the models on the GPU until the fields above are freed (fields drop in order).
    #[cfg(feature = "cuda")]
    _on_gpu: Option<OnGpu>,
}

/// Whisper models on the GPU in this process, so the runtime is reset only when there are none; the lock also keeps
/// a model from loading during a reset.
#[cfg(feature = "cuda")]
static ON_GPU: Mutex<usize> = Mutex::new(0);

/// A model's place in [`ON_GPU`], given up when the model is freed.
#[cfg(feature = "cuda")]
struct OnGpu;

#[cfg(feature = "cuda")]
impl Drop for OnGpu {
    fn drop(&mut self) {
        *ON_GPU.lock().unwrap_or_else(std::sync::PoisonError::into_inner) -= 1;
    }
}

fn fail(message: impl std::fmt::Display) -> Error {
    Error::Tool { tool: "whisper".into(), message: message.to_string() }
}

/// Word timing from the model's cross-attention (DTW) where whisper.cpp knows the model's alignment heads.
fn dtw_preset(model_id: &str) -> Option<DtwModelPreset> {
    let base = model_id.split("-q").next().unwrap_or(model_id);
    Some(match base {
        "tiny" => DtwModelPreset::Tiny,
        "tiny.en" => DtwModelPreset::TinyEn,
        "base" => DtwModelPreset::Base,
        "base.en" => DtwModelPreset::BaseEn,
        "small" => DtwModelPreset::Small,
        "small.en" => DtwModelPreset::SmallEn,
        "medium" => DtwModelPreset::Medium,
        "medium.en" => DtwModelPreset::MediumEn,
        "large-v1" => DtwModelPreset::LargeV1,
        "large-v2" => DtwModelPreset::LargeV2,
        "large-v3" => DtwModelPreset::LargeV3,
        "large-v3-turbo" => DtwModelPreset::LargeV3Turbo,
        _ => return None,
    })
}

impl WhisperTranscriber {
    /// Loads a model file (`model_id` names it in the transcript); `timing` picks how words are timed.
    pub fn new(model: &Path, model_id: &str, timing: WordTiming, use_gpu: bool) -> Result<Self> {
        // whisper.cpp and ggml log to stderr by default; route them into whisper-rs (which drops them).
        whisper_rs::install_logging_hooks();
        let mut params = WhisperContextParameters::default();
        params.use_gpu(use_gpu);
        // whisper.cpp aligns each 30-s window in working memory of a set size and aborts when it runs out: up to 8 MB
        // a head (three copies of up to 448 tokens by 1500 frames). The most heads a family's preset has is 23
        // (large-v2's).
        let (mode, heads) = match timing {
            WordTiming::Family(id) => (dtw_preset(id).map(|model_preset| DtwMode::ModelPreset { model_preset }), 23),
            WordTiming::TopLayers(n) => {
                let per_layer = crate::models::Shape::read(model).map_or(20, |s| s.decoder_heads);
                (Some(DtwMode::TopMost { n_top: n as c_int }), n * per_layer)
            }
            WordTiming::Estimate => (None, 0),
        };
        if let Some(mode) = mode {
            params.dtw_parameters(DtwParameters { mode, dtw_mem_size: (heads as usize * 8 + 16) << 20 });
        }
        let path = model.to_str().ok_or_else(|| fail(format!("model path is not UTF-8: {}", model.display())))?;
        // Counted from before it loads: no reset starts while it does.
        #[cfg(feature = "cuda")]
        let counting = use_gpu.then(|| ON_GPU.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        let ctx = WhisperContext::new_with_params(path, params).map_err(|e| fail(format!("loading {path}: {e}")))?;
        #[cfg(feature = "cuda")]
        let on_gpu = counting.map(|mut n| {
            *n += 1;
            OnGpu
        });
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get().saturating_sub(1).clamp(1, 16)) as i32;
        Ok(Self {
            ctx,
            model_id: model_id.into(),
            threads,
            vad: None,
            #[cfg(feature = "cuda")]
            _on_gpu: on_gpu,
        })
    }

    /// Loads a Silero model to check lines against voice activity detection; after an error it goes without.
    pub fn load_vad(&mut self, model: &Path) -> Result<()> {
        let path = model.to_str().ok_or_else(|| fail(format!("model path is not UTF-8: {}", model.display())))?;
        // On one CPU thread: its work per 32-ms frame is tiny, and more threads only add synchronization (60 s
        // of audio: 0.13 s on one thread, 1.8 s on fifteen).
        let mut params = WhisperVadContextParams::new();
        params.set_n_threads(1);
        params.set_use_gpu(false);
        let vad = WhisperVadContext::new(path, params).map_err(|e| fail(format!("loading {path}: {e}")))?;
        self.vad = Some(Mutex::new(vad));
        Ok(())
    }
}

/// Gives back what the CUDA runtime holds once no model is on the GPU (its context, cuBLAS): whisper.cpp frees its
/// own buffers, but the runtime would otherwise stay as long as the process. What the CUDA driver keeps for the
/// process (a few hundred MB once a model has been on the GPU) stays until it exits. The next model on the GPU
/// starts the runtime again. With a model still on the GPU (another run's), nothing is reset; `false` when a reset
/// failed.
#[cfg(feature = "cuda")]
pub fn release_gpu() -> bool {
    unsafe extern "C" {
        fn cudaDeviceReset() -> i32;
    }
    // cudaErrorInsufficientDriver, cudaErrorNoDevice: whisper.cpp ran on the CPU, nothing to give back.
    const NO_GPU: [i32; 2] = [35, 100];
    let on_gpu = ON_GPU.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if *on_gpu > 0 {
        return true;
    }
    // SAFETY: no whisper model is on the GPU, and none loads while the lock is held: the GPU state the reset destroys
    // is no one's. This whisper.cpp keeps cuBLAS handles, streams and pools per model, not globally.
    let code = unsafe { cudaDeviceReset() };
    code == 0 || NO_GPU.contains(&code)
}

/// One transcription's use of the model: its decoder state, voice activity detection and the cancel token.
struct Session<'a> {
    model: &'a WhisperTranscriber,
    state: WhisperState,
    vad: Option<MutexGuard<'a, WhisperVadContext>>,
    cancel: &'a CancelToken,
}

/// whisper.cpp's abort callback: `user_data` points at the run's cancel flag.
unsafe extern "C" fn stop_requested(user_data: *mut c_void) -> bool {
    // SAFETY: set up in `recognize` to point at an `AtomicBool` that outlives the call.
    unsafe { (*(user_data as *const AtomicBool)).load(Ordering::Relaxed) }
}

/// Who to tell how far a pass is.
struct PassProgress<'a>(&'a dyn Fn(f32));

/// whisper.cpp's progress callback (percent of the pass): `user_data` points at a `PassProgress`. Not whisper-rs's
/// safe wrapper: it wants a `'static` closure and leaks it. (Its new-segment callback, which would give lines as
/// they're recognized, is unreliable with DTW word timing.)
unsafe extern "C" fn pass_progress(
    _: *mut whisper_context,
    _: *mut whisper_state,
    percent: c_int,
    user_data: *mut c_void,
) {
    // SAFETY: set up in `recognize` to point at a `PassProgress` that outlives the call.
    let progress = unsafe { &*(user_data as *const PassProgress<'_>) };
    (progress.0)(percent.clamp(0, 100) as f32 / 100.0);
}

impl Engine for Session<'_> {
    fn languages(&mut self, window: &[f32]) -> Result<Vec<(String, f32)>> {
        let threads = self.model.threads as usize;
        self.state.pcm_to_mel(window, threads).map_err(fail)?;
        let (_, probs) = self.state.lang_detect(0, threads).map_err(fail)?;
        let code = |id: usize| whisper_rs::get_lang_str(id as i32).unwrap_or("?").to_string();
        Ok(probs.into_iter().enumerate().map(|(id, p)| (code(id), p)).collect())
    }

    /// Speech padded 0.3 s; `None` without the model or when detection fails.
    fn speech(&mut self, samples: &[f32], offset_s: f64) -> Option<Vec<(f64, f64)>> {
        let mut params = WhisperVadParams::new();
        params.set_speech_pad(300);
        let spans = self.vad.as_deref_mut()?.segments_from_samples(params, samples).ok()?;
        Some(spans.map(|s| (offset_s + f64::from(s.start) / 100.0, offset_s + f64::from(s.end) / 100.0)).collect())
    }

    fn recognize(
        &mut self,
        samples: &[f32],
        offset_s: f64,
        pass: &Pass<'_>,
        progress: &dyn Fn(f32),
    ) -> Result<Vec<RawSegment>> {
        // Beam search: on stream audio it keeps clearly more of the speech than greedy decoding.
        let mut params = FullParams::new(SamplingStrategy::BeamSearch { beam_size: 5, patience: -1.0 });
        params.set_language(Some(pass.language.unwrap_or("auto")));
        params.set_n_threads(self.model.threads);
        // Nothing carried over from the chunk before.
        params.set_no_context(true);
        if !pass.carry {
            params.set_n_max_text_ctx(0);
        } else if !pass.prompt.is_empty() {
            params.set_initial_prompt(pass.prompt);
        }
        params.set_token_timestamps(true);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_print_special(false);
        params.set_suppress_nst(true);
        self.cancel.check()?;
        // whisper.cpp asks before each computation whether to stop. Not `set_abort_callback_safe`: in whisper-rs
        // 0.16 its trampoline casts the boxed closure to the wrong type and aborts at once.
        let flag = self.cancel.flag();
        let told = PassProgress(progress);
        // SAFETY: the callbacks only read what `flag` (an Arc) and `told` point at, and both outlive `full`, their
        // only caller.
        unsafe {
            params.set_abort_callback(Some(stop_requested));
            params.set_abort_callback_user_data(Arc::as_ptr(&flag) as *mut c_void);
            params.set_progress_callback(Some(pass_progress));
            params.set_progress_callback_user_data(&told as *const PassProgress<'_> as *mut c_void);
        }
        if let Err(e) = self.state.full(params, samples) {
            return Err(if self.cancel.is_cancelled() { Error::Cancelled } else { fail(e) });
        }
        // Timestamps can run a little past the audio; a word can't.
        let end = offset_s + samples.len() as f64 / f64::from(AUDIO_RATE);
        let at = |centis: i64| (offset_s + centis as f64 / 100.0).clamp(offset_s, end);
        let eot = self.model.ctx.token_eot();
        let mut lines = vec![];
        for seg in self.state.as_iter() {
            let (mut tokens, mut logprob) = (vec![], 0.0f32);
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
            lines.push(RawSegment { tokens, no_speech: seg.no_speech_probability(), mean_logprob });
        }
        Ok(lines)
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
        let state = self.ctx.create_state().map_err(fail)?;
        let vad = self.vad.as_ref().map(|v| v.lock().unwrap());
        let checked = vad.is_some();
        let mut session = Session { model: self, state, vad, cancel };
        let recognized = super::transcribe(&mut session, audio, opts, report, cancel)?;
        let provenance = Provenance {
            engine: "whisper.cpp".into(),
            model: self.model_id.clone(),
            language: opts.language.clone().filter(|l| l != "auto"),
            vad: checked,
        };
        Ok(Transcript {
            format: TRANSCRIPT_FORMAT.into(),
            version: TRANSCRIPT_VERSION,
            model: format!("whisper.cpp {}", self.model_id),
            language: recognized.language,
            provenance: Some(provenance),
            segments: recognized.segments,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::Word;

    /// Words of `run` matched to `reference`'s by text, in order (their longest common subsequence), and how far apart
    /// their starts are: the share of `reference` matched, the median and 90th percentile gap, and the shares of gaps
    /// within 0.2 s and 0.5 s.
    fn start_gaps(reference: &[Word], run: &[Word]) -> [f64; 5] {
        let key = |w: &Word| crate::select::normalise(&w.text).concat();
        let (a, b): (Vec<String>, Vec<String>) = (reference.iter().map(key).collect(), run.iter().map(key).collect());
        let same = |i: usize, j: usize| !a[i].is_empty() && a[i] == b[j];
        // common[i][j]: the longest common subsequence of a[i..] and b[j..].
        let mut common = vec![vec![0u32; b.len() + 1]; a.len() + 1];
        for i in (0..a.len()).rev() {
            for j in (0..b.len()).rev() {
                common[i][j] =
                    if same(i, j) { common[i + 1][j + 1] + 1 } else { common[i + 1][j].max(common[i][j + 1]) };
            }
        }
        let (mut i, mut j, mut gaps) = (0, 0, vec![]);
        while i < a.len() && j < b.len() {
            if same(i, j) {
                gaps.push((reference[i].start - run[j].start).abs());
                (i, j) = (i + 1, j + 1);
            } else if common[i + 1][j] >= common[i][j + 1] {
                i += 1;
            } else {
                j += 1;
            }
        }
        gaps.sort_by(f64::total_cmp);
        let n = gaps.len().max(1) as f64;
        let at = |q: f64| gaps.get(((gaps.len().max(1) - 1) as f64 * q).round() as usize).copied().unwrap_or(f64::NAN);
        let within = |s: f64| gaps.iter().filter(|g| **g <= s).count() as f64 / n;
        [gaps.len() as f64 / reference.len().max(1) as f64, at(0.5), at(0.9), within(0.2), within(0.5)]
    }

    /// Word starts by each `WordTiming` against a model's own alignment heads, on ten minutes of the test media, on
    /// the CPU: every head of the top 1, 2 and 4 decoder layers, and whisper's estimate, on `small-q5_1`; `small`'s heads on
    /// `small.en-q5_1`, a model of the same shape (as a fine-tune whose heads may have moved); and each other
    /// whisper.cpp file in `VODSTUDIO_MODELS` (a fine-tune), by each method, against `small-q5_1`'s words. Prints the
    /// gaps; on demand: `cargo test -p vodstudio-core word_timing_methods -- --ignored --nocapture`.
    #[test]
    #[ignore = "ten minutes of audio, a dozen times over: run on demand"]
    fn word_timing_methods() {
        use crate::media::MediaTools;
        use crate::models::{Shape, VAD_MODEL, WHISPER_MODELS, installed, models_dir, whisper_model};
        use crate::moments::Span;
        use crate::testutil;

        let Some(vod) = testutil::test_media() else { return };
        let dir = models_dir();
        let official = |id: &str| whisper_model(id).ok().and_then(|m| installed(&dir, m).map(|p| (m.id, p)));
        let Some((small, small_path)) = official("small-q5_1") else {
            eprintln!("skipped: no small-q5_1 in {}", dir.display());
            return;
        };
        let tools = MediaTools::default();
        let info = tools.probe(&vod).unwrap();
        let wav = testutil::scratch_dir("word_timing").join("audio.wav");
        let span = Span { start: 1140.0, end: 1740.0 };
        tools.extract_audio(&info, &wav, Some(span), &|_| (), &Default::default()).unwrap();
        let audio = AudioInput { path: wav, offset_s: span.start };
        let vad = installed(&dir, &VAD_MODEL);
        let words = |path: &Path, id: &str, timing: WordTiming| -> (Vec<Word>, f64) {
            let started = std::time::Instant::now();
            let mut recognizer = WhisperTranscriber::new(path, id, timing, false).unwrap();
            if let Some(vad) = &vad {
                recognizer.load_vad(vad).unwrap();
            }
            let opts =
                TranscribeOptions { model: id.into(), language: Some("en".into()), vocabulary: vec![], use_gpu: false };
            let t = recognizer.transcribe(&audio, &opts, &|_| (), &Default::default()).unwrap();
            let speed = (span.end - span.start) / started.elapsed().as_secs_f64();
            (t.segments.into_iter().flat_map(|s| s.words).collect(), speed)
        };
        let report = |name: &str, reference: &[Word], (run, speed): &(Vec<Word>, f64)| {
            let [matched, median, p90, near, half] = start_gaps(reference, run);
            eprintln!(
                "{name:<56} {:>5} words, {speed:>4.1}x real time; {:>3.0}% matched; median {median:.2} s, 90% {p90:.2} s; \
                 {:>3.0}% within 0.2 s, {:>3.0}% within 0.5 s",
                run.len(),
                matched * 100.0,
                near * 100.0,
                half * 100.0
            );
        };

        let (reference, speed) = words(&small_path, small, WordTiming::Family(small));
        eprintln!("reference: {small} with its alignment heads, {} words, {speed:.1}x real time", reference.len());
        for (name, timing) in [
            ("small-q5_1, top decoder layer", WordTiming::TopLayers(1)),
            ("small-q5_1, top 2 decoder layers", WordTiming::TopLayers(2)),
            ("small-q5_1, top 4 decoder layers", WordTiming::TopLayers(4)),
            ("small-q5_1, whisper's estimate", WordTiming::Estimate),
        ] {
            report(name, &reference, &words(&small_path, small, timing));
        }
        if let Some((en, en_path)) = official("small.en-q5_1") {
            let own = words(&en_path, en, WordTiming::Family(en));
            report("small.en-q5_1, its own heads (vs small-q5_1)", &reference, &own);
            for (name, timing) in [
                ("small.en-q5_1, small's heads (vs its own)", WordTiming::Family("small")),
                ("small.en-q5_1, top 2 decoder layers (vs its own)", WordTiming::TopLayers(2)),
                ("small.en-q5_1, whisper's estimate (vs its own)", WordTiming::Estimate),
            ] {
                report(name, &own.0, &words(&en_path, en, timing));
            }
        }
        let known: Vec<&str> = WHISPER_MODELS.iter().chain([&VAD_MODEL]).map(|m| m.file).collect();
        let mut others: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok().map(|e| e.path())).collect();
        others.retain(|p| {
            let file = p.file_name().unwrap_or_default().to_string_lossy();
            file.ends_with(".bin") && !known.contains(&file.as_ref())
        });
        others.sort();
        for path in others {
            let Ok(shape) = Shape::read(&path) else { continue };
            let file = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            let n = shape.decoder_layers;
            let mut timings = vec![("top decoder layer".to_string(), WordTiming::TopLayers(1))];
            for top in [2, n].into_iter().filter(|&t| t > 1 && t <= n) {
                timings.push((format!("top {top} decoder layers"), WordTiming::TopLayers(top)));
            }
            timings.dedup();
            timings.push(("whisper's estimate".into(), WordTiming::Estimate));
            if let Some(family) = shape.family() {
                timings.push((format!("{family}'s heads"), WordTiming::Family(family)));
            }
            eprintln!("{file}: {shape:?}");
            for (name, timing) in timings {
                report(&format!("{file}, {name} (vs small-q5_1)"), &reference, &words(&path, &file, timing));
            }
        }
    }

    #[test]
    fn every_official_file_has_word_timings() {
        for m in crate::models::WHISPER_MODELS {
            assert!(dtw_preset(m.id).is_some(), "{}", m.id);
        }
    }

    /// On the GPU: the runtime's memory comes back once the last model is dropped, not while one is loaded, and the
    /// next model works. Reads `VODSTUDIO_TEST_MEDIA` and a speech model in `VODSTUDIO_MODELS`; skipped without them.
    #[cfg(feature = "cuda")]
    #[test]
    fn the_gpu_is_given_back_and_used_again() {
        use crate::media::MediaTools;
        use crate::models::{installed, models_dir, whisper_model};
        use crate::moments::Span;
        use crate::resources::process_memory_mb;
        use crate::testutil;

        let Some(vod) = testutil::test_media() else { return };
        let dir = models_dir();
        let found = ["small-q5_1", "small", "base"]
            .iter()
            .find_map(|id| whisper_model(id).ok().and_then(|m| installed(&dir, m).map(|p| (m, p))));
        let Some((model, path)) = found else { return };
        let tools = MediaTools::default();
        let info = tools.probe(&vod).unwrap();
        let wav = testutil::scratch_dir("whisper_gpu").join("audio.wav");
        tools
            .extract_audio(&info, &wav, Some(Span { start: 600.0, end: 660.0 }), &|_| (), &Default::default())
            .unwrap();
        let opts = TranscribeOptions {
            model: model.id.into(),
            language: Some("en".into()),
            vocabulary: vec![],
            use_gpu: true,
        };
        let audio = AudioInput { path: wav, offset_s: 600.0 };
        let words = |t: &Transcript| t.segments.iter().map(|s| s.words.len()).sum::<usize>();
        let load = || WhisperTranscriber::new(&path, model.id, WordTiming::Family(model.id), true).unwrap();
        let transcribe = |m: &WhisperTranscriber| m.transcribe(&audio, &opts, &|_| (), &Default::default()).unwrap();
        // With a model on the GPU (another run's), nothing is reset: it would pull the runtime from under it.
        let loaded = load();
        assert!(release_gpu());
        let first = transcribe(&loaded);
        drop(loaded);
        let held = process_memory_mb().unwrap();
        assert!(release_gpu());
        let after = process_memory_mb().unwrap();
        eprintln!("memory with the GPU runtime: {held} MB; after giving it back: {after} MB");
        assert!(after + 50 <= held, "{held} MB -> {after} MB");
        let again = transcribe(&load());
        assert!(words(&first) >= 20 && words(&again) >= 20, "{} and {} words", words(&first), words(&again));
        assert!(release_gpu());
    }

    /// Reads `VODSTUDIO_TEST_MEDIA` and a speech model already in `VODSTUDIO_MODELS` (tests never download);
    /// skipped without them.
    #[test]
    fn transcribes_test_media() {
        use crate::media::MediaTools;
        use crate::models::{installed, models_dir, whisper_model};
        use crate::moments::Span;
        use crate::testutil;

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
        let vad = installed(&dir, &crate::models::VAD_MODEL);
        let mut recognizer = WhisperTranscriber::new(&path, model.id, WordTiming::Family(model.id), false).unwrap();
        if let Some(vad) = &vad {
            recognizer.load_vad(vad).unwrap();
        }
        // No language given: it's detected from the audio (the test media is in English).
        let opts = TranscribeOptions { model: model.id.into(), language: None, vocabulary: vec![], use_gpu: false };
        let audio = AudioInput { path: wav, offset_s: 600.0 };
        let seen = std::sync::Mutex::new((0usize, 0usize, 0.0f32, String::new()));
        let report = |e: TranscribeEvent<'_>| {
            let mut s = seen.lock().unwrap();
            match e {
                TranscribeEvent::Line { .. } => s.0 += 1,
                TranscribeEvent::Chunk { chunks, .. } => s.1 = chunks,
                TranscribeEvent::Progress(f) => s.2 = s.2.max(f),
                TranscribeEvent::Language { code, .. } => s.3 = code.to_string(),
            }
        };
        let t = recognizer.transcribe(&audio, &opts, &report, &Default::default()).unwrap();
        let (lines, chunks, done, language) = seen.lock().unwrap().clone();
        assert_eq!((lines, chunks, done), (t.segments.len(), 1, 1.0));
        assert_eq!((language.as_str(), t.language.as_deref()), ("en", Some("en")));
        let words: Vec<&Word> = t.segments.iter().flat_map(|s| &s.words).collect();
        assert!(words.len() >= 20, "{} words in a minute of stream", words.len());
        assert!(words.iter().all(|w| w.start >= 599.5 && w.end <= 660.5 && w.end >= w.start), "times in VOD time");
        assert!(words.windows(2).all(|p| p[1].start >= p[0].start - 0.5), "words in order");

        // Cancelled half a second in: the minute is one chunk, so only whisper.cpp's abort callback can stop it,
        // and it must, well before the whole minute would have taken.
        let full = std::time::Instant::now();
        recognizer.transcribe(&audio, &opts, &|_| (), &Default::default()).unwrap();
        let whole = full.elapsed();
        let cancel = CancelToken::new();
        let stop = cancel.clone();
        let canceller = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(500));
            stop.cancel();
        });
        let started = std::time::Instant::now();
        let err = recognizer.transcribe(&audio, &opts, &|_| (), &cancel).unwrap_err();
        canceller.join().unwrap();
        assert!(matches!(err, Error::Cancelled), "{err}");

        // A minute with nobody talking (the media's long quiet stretch, 32:48-42:03): no lines, not "you".
        if vad.is_some() && info.duration_s > 2160.0 {
            let quiet = testutil::scratch_dir("whisper_media").join("quiet.wav");
            tools
                .extract_audio(&info, &quiet, Some(Span { start: 2100.0, end: 2160.0 }), &|_| (), &Default::default())
                .unwrap();
            let audio = AudioInput { path: quiet, offset_s: 2100.0 };
            let t = recognizer.transcribe(&audio, &opts, &|_| (), &Default::default()).unwrap();
            let lines: Vec<&str> = t.segments.iter().map(|s| s.text.as_str()).collect();
            assert!(lines.is_empty(), "{lines:?}");
        }
        assert!(
            started.elapsed() < whole / 2 + std::time::Duration::from_millis(500),
            "{:?} of {whole:?}",
            started.elapsed()
        );
    }
}
