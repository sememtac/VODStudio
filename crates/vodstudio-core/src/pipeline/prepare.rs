//! The stages that need no model: probe, transcript (imported, reused or recognized), audio extraction and signals.

use std::path::{Path, PathBuf};
#[cfg(feature = "whisper")]
use std::time::Instant;

use serde::Deserialize;

use super::project::{Project, open_project, write};
use super::request::{RunOptions, RunRequest};
use super::stages::{Events, Stage, Stages, blocking, clock, open_log};
#[cfg(feature = "whisper")]
use super::stages::{JobEvent, duration};
use crate::logging::RecordKind;
#[cfg(feature = "whisper")]
use crate::logging::error_chain;
use crate::media::MediaInfo;
use crate::moments::Span;
use crate::signals::Envelope;
use crate::transcript::{TranscribeOptions, Transcript, TranscriptFormat};
use crate::{Error, Result};

/// One line about a probed file: length, picture and sound.
fn describe_media(m: &MediaInfo) -> String {
    let mut parts = vec![clock(m.duration_s)];
    if let Some(v) = &m.video {
        parts.push(format!("{} {}x{} at {:.3} fps", v.codec, v.width, v.height, v.frame_rate.fps()));
    }
    if let Some(a) = &m.audio {
        let tracks =
            if m.audio_streams > 1 { format!(" (first of {} audio tracks)", m.audio_streams) } else { String::new() };
        parts.push(format!("{} {} Hz, {} ch{tracks}", a.codec, a.sample_rate, a.channels));
    }
    parts.join(", ")
}

/// What the stages before selection produce: everything a model needs, nothing that needs a model.
#[derive(Debug, Clone)]
pub struct Prepared {
    pub project: Project,
    pub media: MediaInfo,
    pub transcript: Transcript,
    pub envelope: Envelope,
    /// The part of the VOD covered, inside it (`None` = all of it).
    pub segment: Option<Span>,
}

/// The stages that need no model: probe, transcript (imported, reused or recognized), audio extraction and
/// signals. Artifacts already in `Work/` are reused.
pub async fn prepare(request: &RunRequest, opts: &RunOptions, events: &Events) -> Result<Prepared> {
    let project = open_project(request, opts)?;
    let request = RunRequest { profile: request.profile.tidy(), ..request.clone() };
    let stages = Stages::new(events.clone(), open_log(&project, "prepare", events)?);
    let prepared = prepare_with(project, &request, opts, &stages).await;
    match &prepared {
        Ok(p) => stages.record(None, RecordKind::Done, format!("Prepared: {}", describe_transcript(&p.transcript))),
        Err(e) => stages.stopped(e),
    }
    prepared
}

/// `1,234 lines, 15,678 words`.
fn describe_transcript(t: &Transcript) -> String {
    let words: usize = t.segments.iter().map(|s| s.words.len()).sum();
    format!("{} lines, {words} words ({})", t.segments.len(), t.model)
}

pub(super) async fn prepare_with(
    project: Project,
    request: &RunRequest,
    opts: &RunOptions,
    stages: &Stages,
) -> Result<Prepared> {
    opts.cancel.check()?;
    stages.start(Stage::Probe);
    let (tools, path) = (opts.tools.clone(), project.vod.clone());
    let media = blocking(move || tools.probe(&path)).await?;
    write(&project.path(Project::PROBE), serde_json::to_string_pretty(&media)?.as_bytes())?;
    stages.detail(Stage::Probe, describe_media(&media));
    let segment = match project.segment {
        None => None,
        Some(asked) => {
            let s = Span { start: asked.start.max(0.0), end: asked.end.min(media.duration_s) };
            if s.end - s.start < 1.0 {
                return Err(Error::Invalid(format!(
                    "segment {}-{} isn't inside the VOD (0:00:00-{})",
                    clock(asked.start),
                    clock(asked.end),
                    clock(media.duration_s)
                )));
            }
            let (part, all) = (clock(s.end - s.start), clock(media.duration_s));
            stages.detail(Stage::Probe, format!("segment {}-{}: {part} of {all}", clock(s.start), clock(s.end)));
            Some(s)
        }
    };
    stages.finish(Stage::Probe);
    // Everything below is in VOD time; with a segment, only that part is extracted, transcribed and read.
    let (from, length) = segment.map_or((0.0, media.duration_s), |s| (s.start, s.end - s.start));
    let cut = |t: Transcript| match segment {
        Some(s) => t.within(s),
        None => t,
    };

    let transcript_path = project.path(Project::TRANSCRIPT);
    let imported = match &request.transcript {
        Some(src) => {
            let t = cut(Transcript::load(src)?);
            write(&transcript_path, t.export(TranscriptFormat::Json)?.as_bytes())?;
            stages.note(format!("Using transcript from {}", src.display()));
            Some(t)
        }
        None => match reusable_transcript(
            &project,
            &request.profile.speech,
            request.output_base.as_deref(),
            opts.work_dir.as_deref(),
        ) {
            Some(path) if path == transcript_path => {
                stages.note("Reusing transcript from an earlier run with these speech settings");
                Some(Transcript::load(&transcript_path)?)
            }
            Some(path) => {
                let t = cut(Transcript::load(&path)?);
                write(&transcript_path, t.export(TranscriptFormat::Json)?.as_bytes())?;
                let cut_to = if segment.is_some() { ", cut to segment" } else { "" };
                stages.note(format!("Using transcript of whole VOD from an earlier run ({}){cut_to}", path.display()));
                Some(t)
            }
            None => {
                if transcript_path.is_file() {
                    stages.note("Transcript in Work/ was made with other speech settings: transcribing again");
                }
                None
            }
        },
    };

    let wav = project.path(Project::AUDIO);
    let envelope_path = project.path(Project::ENVELOPE);
    if (imported.is_none() || !envelope_path.is_file()) && !wav.is_file() {
        opts.cancel.check()?;
        stages.start(Stage::ExtractAudio);
        let (tools, info, out, st, cancel) =
            (opts.tools.clone(), media.clone(), wav.clone(), stages.clone(), opts.cancel.clone());
        let total = length;
        blocking(move || {
            let progress = |f: f32| {
                let detail = Some(format!("{} of {}", clock(f64::from(f) * total), clock(total)));
                st.progress(Stage::ExtractAudio, f, detail)
            };
            tools.extract_audio(&info, &out, segment, &progress, &cancel)
        })
        .await?;
        stages.finish(Stage::ExtractAudio);
    }

    let transcript = match imported {
        Some(t) => t,
        None => {
            let t = transcribe(&wav, from, length, request, opts, stages).await?;
            write(&transcript_path, t.export(TranscriptFormat::Json)?.as_bytes())?;
            t
        }
    };

    let mut envelope = if envelope_path.is_file() {
        Envelope::load(&envelope_path)?
    } else {
        opts.cancel.check()?;
        stages.start(Stage::Signals);
        let env = blocking(move || {
            let env = Envelope::from_wav(&wav)?;
            env.save(&envelope_path)?;
            Ok(env)
        })
        .await?;
        stages.finish(Stage::Signals);
        env
    };
    envelope.start_s = from;
    Ok(Prepared { project, media, transcript, envelope, segment })
}

/// Recognizes `wav` with whisper.cpp, fetching the speech model on first use.
#[cfg(feature = "whisper")]
async fn transcribe(
    wav: &Path,
    offset: f64,
    total: f64,
    request: &RunRequest,
    opts: &RunOptions,
    stages: &Stages,
) -> Result<Transcript> {
    use crate::models;
    use crate::transcript::{AudioInput, TranscribeEvent, Transcriber};
    let speech = &request.profile.speech;
    let dir = request.models_dir.clone().unwrap_or_else(models::models_dir);
    let model = models::SpeechFile::parse(&speech.model)?;
    let id = model.id();
    let model_path = match (model.installed(&dir), &model) {
        (Some(path), _) => path,
        // A fine-tune is downloaded when it's picked, not by a run.
        (None, models::SpeechFile::FineTune(_)) => {
            return Err(Error::Invalid(format!(
                "{id} isn't downloaded: download it in Settings, or with `vodstudio models --kind speech --install {id}`"
            )));
        }
        (None, models::SpeechFile::Official(model)) => {
            let mb = model.size as f64 / 1e6;
            stages.start(Stage::Download);
            stages.note(format!("Downloading speech model {} ({mb:.0} MB) to {}", model.id, dir.display()));
            let st = stages.clone();
            let progress = move |f: f32| {
                let detail = Some(format!("{:.0} of {mb:.0} MB", f64::from(f) * mb));
                st.progress(Stage::Download, f, detail)
            };
            let path = models::ensure(&dir, model, &progress, &opts.cancel).await?;
            stages.finish(Stage::Download);
            path
        }
    };
    // Voice activity detection's model (under 1 MB) comes along; without it, lines aren't checked for speech.
    let vad_path = match models::installed(&dir, &models::VAD_MODEL) {
        Some(path) => Ok(path),
        None => match models::ensure(&dir, &models::VAD_MODEL, &|_| (), &opts.cancel).await {
            Ok(path) => Ok(path),
            Err(Error::Cancelled) => return Err(Error::Cancelled),
            Err(e) => Err(error_chain(&e)),
        },
    };
    opts.cancel.check()?;
    stages.start(Stage::Transcribe);
    let on_gpu = speech.use_gpu && cfg!(feature = "cuda");
    let device = if on_gpu { "GPU" } else { "CPU" };
    let (wav, speech, st, cancel) = (wav.to_path_buf(), speech.clone(), stages.clone(), opts.cancel.clone());
    let before_mb = crate::resources::process_memory_mb();
    let timing = model.timing(&model_path);
    let timed = match timing {
        crate::speech::WordTiming::Family(_) => String::new(),
        crate::speech::WordTiming::TopLayers(n) => format!(", words timed by its top {n} decoder layers"),
        crate::speech::WordTiming::Estimate => ", words timed by whisper's estimate".into(),
    };
    // The speech model lives in this closure: it's released when transcription ends.
    let transcript = blocking(move || {
        let loading = Instant::now();
        let mut recognizer = crate::speech::WhisperTranscriber::new(&model_path, &id, timing, speech.use_gpu)?;
        let vad = vad_path.and_then(|path| recognizer.load_vad(&path).map_err(|e| error_chain(&e)));
        // What was loaded, not only what was asked for.
        let checks = if vad.is_ok() { "voice activity detection" } else { "no voice activity detection" };
        let language = speech.language.as_deref().unwrap_or("detected");
        st.detail(
            Stage::Transcribe,
            format!(
                "whisper.cpp {id} on {device}, {checks}{timed}, language {language}, {} names and words to expect; \
                 loaded in {}",
                speech.vocabulary.len(),
                duration(loading.elapsed().as_secs_f64())
            ),
        );
        if let Err(why) = vad {
            st.warn(format!("no voice activity detection: {why}"));
        }
        let report = |e: TranscribeEvent<'_>| match e {
            TranscribeEvent::Progress(f) => {
                let detail = Some(format!("{} of {}", clock(f64::from(f) * total), clock(total)));
                st.progress(Stage::Transcribe, f, detail)
            }
            TranscribeEvent::Line { start, text } => (st.events)(JobEvent::Heard { start, text: text.into() }),
            TranscribeEvent::Language { code, confidence, probes } => st.detail(
                Stage::Transcribe,
                format!(
                    "language {code}: heard in {probes} stretch{} across VOD ({:.0}% sure)",
                    if probes == 1 { "" } else { "es" },
                    confidence * 100.0
                ),
            ),
            TranscribeEvent::Chunk { index, chunks, start, end, seconds, segments, words, drops, redone, speech_s } => {
                // The numbers too, for tools: lines dropped by filter, speed (seconds of audio per second).
                let data = serde_json::json!({
                    "chunk": index + 1, "chunks": chunks, "start_s": start, "end_s": end, "seconds": seconds,
                    "lines": segments, "words": words, "speech_s": speech_s, "redone": redone, "dropped": drops,
                    "speed": if seconds > 0.0 { Some((end - start) / seconds) } else { None },
                });
                let span = format!("chunk {} of {chunks} ({}-{})", index + 1, clock(start), clock(end));
                if speech_s.is_some_and(|s| s < 1.0) {
                    return st.detail_data(Stage::Transcribe, format!("{span}: no speech, skipped"), data);
                }
                let mut notes = vec![];
                if let Some(s) = speech_s {
                    notes.push(format!("speech {}", clock(s)));
                }
                if drops.total() > 0 {
                    notes.push(format!("dropped {}", drops.describe()));
                }
                if redone {
                    notes.push("redone window by window: first pass was mostly noise".into());
                }
                let notes = if notes.is_empty() { String::new() } else { format!(" ({})", notes.join("; ")) };
                // Speed: seconds of audio recognized per second.
                let speed =
                    if seconds > 0.0 { format!(" ({:.1}x real time)", (end - start) / seconds) } else { String::new() };
                let took = duration(seconds);
                let message = format!("{span}: {segments} lines, {words} words{notes}; {took}{speed}");
                st.detail_data(Stage::Transcribe, message, data)
            }
        };
        let transcript = recognizer.transcribe(&AudioInput { path: wav, offset_s: offset }, &speech, &report, &cancel);
        // The model goes now, and on the GPU the runtime it started with it (unless another run's model is there):
        // an app that keeps running would otherwise hold their memory until it closes.
        drop(recognizer);
        #[cfg(feature = "cuda")]
        if speech.use_gpu && !crate::speech::release_gpu() {
            st.warn("couldn't give back the GPU runtime's memory (it's held until VODStudio closes)");
        }
        transcript
    })
    .await?;
    stages.detail(Stage::Transcribe, describe_transcript(&transcript));
    let after_mb = crate::resources::process_memory_mb();
    if let (Some(before), Some(after)) = (before_mb, after_mb) {
        // The CUDA driver keeps part of what it took until the process ends (`release_gpu`).
        let gpu = if on_gpu { " (GPU runtime keeps part until VODStudio closes)" } else { "" };
        let message =
            format!("speech model released: VODStudio's memory {after} MB, {before} MB before it loaded{gpu}");
        let kept_mb = after.saturating_sub(before);
        let data = serde_json::json!({ "memory_mb": after, "before_model_mb": before, "kept_mb": kept_mb });
        stages.detail_data(Stage::Transcribe, message, data);
    }
    stages.finish(Stage::Transcribe);
    Ok(transcript)
}

#[cfg(not(feature = "whisper"))]
async fn transcribe(
    _wav: &Path,
    _offset: f64,
    _total: f64,
    _request: &RunRequest,
    _opts: &RunOptions,
    _stages: &Stages,
) -> Result<Transcript> {
    Err(Error::NotImplemented("transcription in this build (cargo feature `whisper`); pass a transcript instead"))
}

/// The transcript a run of `project` reuses instead of transcribing: its own from an earlier run, or one of the
/// whole VOD in the VOD's own output folder under `output_base` (a named job's folder and a segment's start without
/// one; a segment cuts it to its part), either made with `speech`.
pub fn reusable_transcript(
    project: &Project,
    speech: &TranscribeOptions,
    output_base: Option<&Path>,
    work_dir: Option<&Path>,
) -> Option<PathBuf> {
    let own = project.path(Project::TRANSCRIPT);
    let whole = Project::plan(&project.vod, None, output_base, work_dir, None).path(Project::TRANSCRIPT);
    [own, whole].into_iter().filter(|p| p.is_file()).find(|p| {
        // Only the source is needed: a quick look, not a full check.
        #[derive(Deserialize)]
        struct Head {
            #[serde(default)]
            language: Option<String>,
            #[serde(default)]
            provenance: Option<crate::transcript::Provenance>,
        }
        std::fs::read_to_string(p).ok().and_then(|text| serde_json::from_str::<Head>(&text).ok()).is_some_and(|h| {
            Transcript { language: h.language, provenance: h.provenance, ..Default::default() }.answers(speech)
        })
    })
}
