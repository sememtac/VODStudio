//! Jobs: one VOD through the pipeline. Results go to the VOD's output folder (`<VOD name>/` with `Edit/`,
//! `Analysis/` and `Clips/`) and every stage's artifacts to its `Work/` folder, so a job resumes after a crash or a
//! cancel, and the agent API can run single stages.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::cancel::CancelToken;
use crate::criteria::Criteria;
use crate::llm::{LlmProvider, ModelRef, ProviderConfig};
use crate::media::{FrameRate, MediaInfo, MediaTools};
use crate::moments::Moment;
use crate::output::{OutputRequest, TextFormat, moments_csv, moments_markdown};
use crate::select::{MediaSignals, RankOptions, Selection, SelectionReport, TrimRules};
use crate::signals::Envelope;
use crate::timeline::{Bumper, BumperSource, Fcp7Xml, Timeline, TimelineExporter, TimelineFormat};
use crate::transcript::{TranscribeOptions, Transcript, TranscriptFormat};
use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Probe,
    /// Fetching speech models on first use.
    Download,
    ExtractAudio,
    Transcribe,
    Signals,
    Select,
    Ground,
    Rank,
    Trim,
    Export,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum SelectionStrategy {
    /// The model judges short overlapping windows; works with small local models and gives tight cuts.
    WindowJudge { window_s: f64, hop_s: f64, picks_per_window: u32 },
    /// The model reads long chunks and returns a shortlist; needs a large context window.
    ChunkReader { chunk_tokens: u32, overlap_s: f64 },
}

impl Default for SelectionStrategy {
    fn default() -> Self {
        Self::WindowJudge { window_s: 120.0, hop_s: 60.0, picks_per_window: 1 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub vod: PathBuf,
    pub criteria: Criteria,
    pub strategy: SelectionStrategy,
    pub model: ModelRef,
    pub outputs: Vec<OutputRequest>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "event")]
pub enum JobEvent {
    StageStarted {
        stage: Stage,
    },
    Progress {
        stage: Stage,
        fraction: f32,
        /// Where it is, in words ("window 37 of 233").
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    StageFinished {
        stage: Stage,
    },
    /// Something worth telling the user: what's reused, what's downloading, where the results went.
    Note {
        message: String,
    },
    Failed {
        stage: Stage,
        message: String,
    },
    Done,
}

/// Where a run reports progress (the CLI prints it, the app shows it, the API streams it).
pub type Events = Arc<dyn Fn(JobEvent) + Send + Sync>;

/// A VOD's output folder, `<base>/<VOD name>/` (base: the VOD's own folder unless one is chosen). Results go to
/// `Edit/` (timelines), `Analysis/` (transcript, moment lists, `run.json`) and `Clips/`; the stages' artifacts to
/// `Work/`, which the next run reuses and which is safe to delete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Project {
    pub vod: PathBuf,
    pub root: PathBuf,
    pub work: PathBuf,
}

impl Project {
    pub const PROBE: &'static str = "probe.json";
    pub const TRANSCRIPT: &'static str = "transcript.json";
    pub const AUDIO: &'static str = "audio.wav";
    pub const ENVELOPE: &'static str = "envelope.f32";
    pub const MOMENTS: &'static str = "moments.json";
    /// In `Analysis/`: the run's settings, results summary and timings.
    pub const RUN_REPORT: &'static str = "run.json";

    /// Where the folders go, without creating anything. `work` overrides the `Work/` folder.
    pub fn plan(vod: &Path, base: Option<&Path>, work: Option<&Path>) -> Self {
        let vod = std::path::absolute(vod).unwrap_or_else(|_| vod.to_path_buf());
        let stem = vod.file_stem().map_or_else(|| "vod".into(), |s| s.to_string_lossy().into_owned());
        let base = base.map(Path::to_path_buf).unwrap_or_else(|| vod.parent().unwrap_or(Path::new(".")).to_path_buf());
        let root = base.join(stem);
        let work = work.map(Path::to_path_buf).unwrap_or_else(|| root.join("Work"));
        Self { vod, root, work }
    }

    /// [`Project::plan`], creating the output and work folders.
    pub fn open(vod: &Path, base: Option<&Path>, work: Option<&Path>) -> Result<Self> {
        let project = Self::plan(vod, base, work);
        for dir in [&project.root, &project.work] {
            std::fs::create_dir_all(dir).map_err(|source| Error::Io { path: dir.clone(), source })?;
        }
        Ok(project)
    }

    /// A stage artifact in `Work/`.
    pub fn path(&self, name: &str) -> PathBuf {
        self.work.join(name)
    }

    pub fn edit(&self) -> PathBuf {
        self.root.join("Edit")
    }

    pub fn analysis(&self) -> PathBuf {
        self.root.join("Analysis")
    }

    pub fn clips(&self) -> PathBuf {
        self.root.join("Clips")
    }

    /// The VOD's name without extension, for output file names.
    pub fn stem(&self) -> String {
        self.vod.file_stem().map_or_else(|| "vod".into(), |s| s.to_string_lossy().into_owned())
    }
}

/// Everything about a run that isn't the job itself.
#[derive(Debug, Clone)]
pub struct RunOptions {
    /// Results go to `<output_base>/<VOD name>/`; `None` = next to the VOD.
    pub output_base: Option<PathBuf>,
    /// Where the stages' artifacts go; `None` = `Work/` in the output folder.
    pub work_dir: Option<PathBuf>,
    /// A transcript to use instead of transcribing (copied into `Work/`).
    pub transcript: Option<PathBuf>,
    /// How to transcribe when there's no transcript yet.
    pub speech: TranscribeOptions,
    /// Where speech models are kept; `None` = `VODSTUDIO_MODELS` or the OS's local data folder.
    pub models_dir: Option<PathBuf>,
    pub tools: MediaTools,
    pub rank: RankOptions,
    pub trim: TrimRules,
    pub temperature: f32,
    pub cancel: CancelToken,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            output_base: None,
            work_dir: None,
            transcript: None,
            speech: TranscribeOptions::default(),
            models_dir: None,
            tools: MediaTools::default(),
            rank: RankOptions::default(),
            trim: TrimRules::default(),
            temperature: DEFAULT_TEMPERATURE,
            cancel: CancelToken::new(),
        }
    }
}

const DEFAULT_TEMPERATURE: f32 = 0.2;

fn default_temperature() -> f32 {
    DEFAULT_TEMPERATURE
}

/// Everything a run needs, as JSON: what the desktop app sends and `vodstudio job` reads.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunRequest {
    pub vod: PathBuf,
    /// Results go to `<output_base>/<VOD name>/`; `None` = next to the VOD.
    #[serde(default)]
    pub output_base: Option<PathBuf>,
    pub criteria: Criteria,
    pub model: ModelRef,
    /// The provider's base URL, for a runtime elsewhere or an OpenAI-compatible server that isn't built in.
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub strategy: SelectionStrategy,
    /// Use this transcript instead of transcribing.
    #[serde(default)]
    pub transcript: Option<PathBuf>,
    #[serde(default)]
    pub speech: TranscribeOptions,
    #[serde(default)]
    pub models_dir: Option<PathBuf>,
    pub outputs: Vec<OutputRequest>,
    #[serde(default)]
    pub rank: RankOptions,
    #[serde(default)]
    pub trim: TrimRules,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
}

impl RunRequest {
    pub fn provider(&self) -> Result<ProviderConfig> {
        ProviderConfig::resolve(&self.model.provider, self.base_url.as_deref())
    }

    pub fn into_parts(self) -> (Job, RunOptions) {
        let job = Job {
            id: "request".into(),
            vod: self.vod,
            criteria: self.criteria,
            strategy: self.strategy,
            model: self.model,
            outputs: self.outputs,
        };
        let opts = RunOptions {
            output_base: self.output_base,
            transcript: self.transcript,
            speech: self.speech,
            models_dir: self.models_dir,
            rank: self.rank,
            trim: self.trim,
            temperature: self.temperature,
            ..RunOptions::default()
        };
        (job, opts)
    }
}

/// Runs a [`RunRequest`]: connects to its model provider (local runtimes need no key) and runs the job.
pub async fn run_request(req: RunRequest, events: Events, cancel: CancelToken) -> Result<(RunSummary, Vec<Moment>)> {
    let provider = req.provider()?.connect(None)?;
    let (job, opts) = req.into_parts();
    run(&job, provider.as_ref(), &RunOptions { cancel, ..opts }, events).await
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MontageSummary {
    pub moments: usize,
    pub airtime_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptInfo {
    pub model: String,
    pub segments: usize,
    pub words: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StageTime {
    pub stage: Stage,
    pub seconds: f64,
}

/// What a run did: its settings, results and timings. Written to `Analysis/run.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSummary {
    pub vodstudio: String,
    pub finished_unix: u64,
    pub vod: PathBuf,
    pub output_dir: PathBuf,
    pub work_dir: PathBuf,
    pub media: MediaInfo,
    pub transcript: TranscriptInfo,
    pub criteria: Criteria,
    pub model: ModelRef,
    pub strategy: SelectionStrategy,
    pub selection: SelectionReport,
    pub moments: usize,
    pub montage: Option<MontageSummary>,
    pub outputs: Vec<PathBuf>,
    pub stages: Vec<StageTime>,
}

/// A finished run's report and moments, read back from its output folder.
pub fn load_results(output_dir: &Path) -> Result<(RunSummary, Vec<Moment>)> {
    let read = |path: PathBuf| -> Result<String> {
        std::fs::read_to_string(&path).map_err(|source| Error::Io { path: path.clone(), source })
    };
    let parse = |path: PathBuf, e: serde_json::Error| Error::Parse { path, message: e.to_string() };
    let analysis = output_dir.join("Analysis");
    let (report, moments) = (analysis.join(Project::RUN_REPORT), analysis.join(Project::MOMENTS));
    let summary_text = read(report.clone())?;
    let summary = serde_json::from_str(&summary_text).map_err(|e| parse(report, e))?;
    let moments_text = read(moments.clone())?;
    let list = serde_json::from_str(&moments_text).map_err(|e| parse(moments, e))?;
    Ok((summary, list))
}

fn write(path: &Path, contents: &[u8]) -> Result<()> {
    std::fs::write(path, contents).map_err(|source| Error::Io { path: path.into(), source })
}

fn create_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|source| Error::Io { path: dir.into(), source })
}

/// Runs blocking work (ffmpeg, file crunching) off the async threads.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
    tokio::task::spawn_blocking(f).await.map_err(|e| Error::Tool { tool: "worker".into(), message: e.to_string() })?
}

/// Reports stages to the run's listener and times them for the summary.
struct Stages {
    events: Events,
    open: Mutex<Vec<(Stage, Instant)>>,
    times: Mutex<Vec<StageTime>>,
}

impl Stages {
    fn new(events: Events) -> Self {
        Self { events, open: Mutex::default(), times: Mutex::default() }
    }

    fn start(&self, stage: Stage) {
        (self.events)(JobEvent::StageStarted { stage });
        self.open.lock().unwrap().push((stage, Instant::now()));
    }

    fn finish(&self, stage: Stage) {
        (self.events)(JobEvent::StageFinished { stage });
        let mut open = self.open.lock().unwrap();
        if let Some(i) = open.iter().position(|(s, _)| *s == stage) {
            let (stage, at) = open.remove(i);
            self.times.lock().unwrap().push(StageTime { stage, seconds: at.elapsed().as_secs_f64() });
        }
    }

    fn note(&self, message: impl Into<String>) {
        (self.events)(JobEvent::Note { message: message.into() });
    }

    fn times(&self) -> Vec<StageTime> {
        self.times.lock().unwrap().clone()
    }
}

/// What the stages before selection produce: everything a model needs, nothing that needs a model.
#[derive(Debug, Clone)]
pub struct Prepared {
    pub project: Project,
    pub media: MediaInfo,
    pub transcript: Transcript,
    pub envelope: Envelope,
}

/// The stages that need no model: probe, transcript (imported, reused or recognized), audio extraction and
/// signals. Artifacts already in `Work/` are reused.
pub async fn prepare(vod: &Path, opts: &RunOptions, events: &Events) -> Result<Prepared> {
    prepare_with(vod, opts, &Stages::new(events.clone())).await
}

fn clock(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

async fn prepare_with(vod: &Path, opts: &RunOptions, stages: &Stages) -> Result<Prepared> {
    let project = Project::open(vod, opts.output_base.as_deref(), opts.work_dir.as_deref())?;
    opts.cancel.check()?;
    stages.start(Stage::Probe);
    let (tools, path) = (opts.tools.clone(), project.vod.clone());
    let media = blocking(move || tools.probe(&path)).await?;
    write(&project.path(Project::PROBE), serde_json::to_string_pretty(&media)?.as_bytes())?;
    stages.finish(Stage::Probe);

    let transcript_path = project.path(Project::TRANSCRIPT);
    let imported = match &opts.transcript {
        Some(src) => {
            let t = Transcript::load(src)?;
            write(&transcript_path, t.export(TranscriptFormat::Json)?.as_bytes())?;
            stages.note(format!("Using the transcript from {}", src.display()));
            Some(t)
        }
        None if transcript_path.is_file() => {
            stages.note("Reusing the transcript from an earlier run (delete Work/transcript.json to redo it)");
            Some(Transcript::load(&transcript_path)?)
        }
        None => None,
    };

    let wav = project.path(Project::AUDIO);
    let envelope_path = project.path(Project::ENVELOPE);
    if (imported.is_none() || !envelope_path.is_file()) && !wav.is_file() {
        opts.cancel.check()?;
        stages.start(Stage::ExtractAudio);
        let (tools, info, out, ev, cancel) =
            (opts.tools.clone(), media.clone(), wav.clone(), stages.events.clone(), opts.cancel.clone());
        let total = media.duration_s;
        blocking(move || {
            let progress = |f: f32| {
                let detail = Some(format!("{} of {}", clock(f64::from(f) * total), clock(total)));
                ev(JobEvent::Progress { stage: Stage::ExtractAudio, fraction: f, detail })
            };
            tools.extract_audio(&info, &out, None, &progress, &cancel)
        })
        .await?;
        stages.finish(Stage::ExtractAudio);
    }

    let transcript = match imported {
        Some(t) => t,
        None => {
            let t = transcribe(&wav, opts, stages).await?;
            write(&transcript_path, t.export(TranscriptFormat::Json)?.as_bytes())?;
            t
        }
    };

    let envelope = if envelope_path.is_file() {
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
    Ok(Prepared { project, media, transcript, envelope })
}

/// Recognizes `wav` with whisper.cpp, fetching the speech model on first use.
#[cfg(feature = "whisper")]
async fn transcribe(wav: &Path, opts: &RunOptions, stages: &Stages) -> Result<Transcript> {
    use crate::models;
    use crate::transcript::{AudioInput, Transcriber};
    let dir = opts.models_dir.clone().unwrap_or_else(models::models_dir);
    let model = models::whisper_model(&opts.speech.model)?;
    let model_path = match models::installed(&dir, model) {
        Some(path) => path,
        None => {
            let mb = model.size as f64 / 1e6;
            stages.start(Stage::Download);
            stages.note(format!("Downloading the {} speech model ({mb:.0} MB) to {}", model.id, dir.display()));
            let ev = stages.events.clone();
            let progress = move |f: f32| {
                let detail = Some(format!("{:.0} of {mb:.0} MB", f64::from(f) * mb));
                ev(JobEvent::Progress { stage: Stage::Download, fraction: f, detail })
            };
            let path = models::ensure(&dir, model, &progress, &opts.cancel).await?;
            stages.finish(Stage::Download);
            path
        }
    };
    opts.cancel.check()?;
    stages.start(Stage::Transcribe);
    let (wav, speech, ev, cancel) =
        (wav.to_path_buf(), opts.speech.clone(), stages.events.clone(), opts.cancel.clone());
    let transcript = blocking(move || {
        let recognizer = crate::whisper::WhisperTranscriber::new(&model_path, model.id, speech.use_gpu)?;
        let progress = |fraction| ev(JobEvent::Progress { stage: Stage::Transcribe, fraction, detail: None });
        recognizer.transcribe(&AudioInput { path: wav, offset_s: 0.0 }, &speech, &progress, &cancel)
    })
    .await?;
    stages.finish(Stage::Transcribe);
    Ok(transcript)
}

#[cfg(not(feature = "whisper"))]
async fn transcribe(_wav: &Path, _opts: &RunOptions, _stages: &Stages) -> Result<Transcript> {
    Err(Error::NotImplemented("transcription in this build (cargo feature `whisper`); pass a transcript instead"))
}

/// One VOD through the whole pipeline: [`prepare`], then selection and the requested outputs. Stages whose
/// artifacts are already in `Work/` are skipped (the judge's log resumes window by window).
pub async fn run(
    job: &Job,
    provider: &dyn LlmProvider,
    opts: &RunOptions,
    events: Events,
) -> Result<(RunSummary, Vec<Moment>)> {
    let stages = Stages::new(events.clone());
    let Prepared { project, media, transcript, envelope } = prepare_with(&job.vod, opts, &stages).await?;
    let loudness = envelope.loudness();

    opts.cancel.check()?;
    stages.start(Stage::Select);
    stages.note(format!("Finding moments with {} (the first request loads the model)", job.model));
    let selection = Selection {
        criteria: &job.criteria,
        provider,
        model: job.model.clone(),
        strategy: job.strategy.clone(),
        rank: opts.rank.clone(),
        trim: opts.trim.clone(),
        temperature: opts.temperature,
        cancel: opts.cancel.clone(),
    };
    let signals = MediaSignals {
        loudness: Some(&loudness),
        envelope: Some(&envelope),
        frame_rate: media.video.as_ref().map(|v| v.frame_rate),
        duration_s: media.duration_s,
    };
    let progress = |done: usize, total: usize| {
        (stages.events)(JobEvent::Progress {
            stage: Stage::Select,
            fraction: done as f32 / total.max(1) as f32,
            detail: Some(format!("window {done} of {total}")),
        })
    };
    let (moments, report) = selection.run(&transcript, signals, Some(&project.work), &progress).await?;
    write(&project.path(Project::MOMENTS), serde_json::to_string_pretty(&moments)?.as_bytes())?;
    stages.finish(Stage::Select);

    stages.start(Stage::Export);
    let stem = project.stem();
    let (edit, analysis) = (project.edit(), project.analysis());
    create_dir(&analysis)?;
    let rate = media.video.as_ref().map(|v| v.frame_rate).unwrap_or(FrameRate { num: 30, den: 1 });
    let (mut outputs, mut montage) = (vec![], None);
    for request in &job.outputs {
        let path = match request {
            OutputRequest::Transcript { format } => {
                let ext = match format {
                    TranscriptFormat::Srt => "srt",
                    TranscriptFormat::Vtt => "vtt",
                    TranscriptFormat::Txt => "txt",
                    TranscriptFormat::Json => "json",
                };
                let path = analysis.join(format!("transcript.{ext}"));
                write(&path, transcript.export(*format)?.as_bytes())?;
                path
            }
            OutputRequest::Text { format } => {
                let (ext, text) = match format {
                    TextFormat::Markdown => ("md", moments_markdown(&format!("{stem}: moments"), &moments, rate)),
                    TextFormat::Csv => ("csv", moments_csv(&moments, rate)),
                    TextFormat::Json => ("json", serde_json::to_string_pretty(&moments)?),
                };
                let path = analysis.join(format!("moments.{ext}"));
                write(&path, text.as_bytes())?;
                path
            }
            OutputRequest::Selects { format, gap_s } => {
                create_dir(&edit)?;
                let timeline = Timeline::selects(&format!("{stem} selects"), &media, &moments, *gap_s)?;
                export_timeline(&timeline, *format, &edit.join(format!("{stem}_selects.xml")))?
            }
            OutputRequest::Montage { target_s, format, bumper, preview_render } => {
                if *preview_render {
                    return Err(Error::NotImplemented("montage preview render"));
                }
                let bumper_media = match &bumper.source {
                    BumperSource::None => None,
                    BumperSource::File { path } => {
                        let (tools, path) = (opts.tools.clone(), path.clone());
                        Some(blocking(move || tools.probe(&path)).await?)
                    }
                    BumperSource::Generated { .. } => return Err(Error::NotImplemented("generated bumpers")),
                };
                let b = bumper_media.as_ref().map(|m| Bumper {
                    media: m,
                    length_s: bumper.length_s,
                    at_ends: bumper.at_ends,
                });
                create_dir(&edit)?;
                let timeline = Timeline::montage(&format!("{stem} montage"), &media, &moments, *target_s, b)?;
                let n = timeline.markers.len();
                montage = Some(MontageSummary { moments: n, airtime_s: timeline.duration_s() });
                export_timeline(&timeline, *format, &edit.join(format!("{stem}_montage.xml")))?
            }
            OutputRequest::Clips { .. } => return Err(Error::NotImplemented("review clips")),
        };
        if !outputs.contains(&path) {
            outputs.push(path);
        }
    }
    // The moment list the app (and any rerun of the export) reads back, whatever else was asked for.
    let moments_json = analysis.join(Project::MOMENTS);
    write(&moments_json, serde_json::to_string_pretty(&moments)?.as_bytes())?;
    if !outputs.contains(&moments_json) {
        outputs.push(moments_json);
    }
    stages.finish(Stage::Export);

    let words = transcript.segments.iter().map(|s| s.words.len()).sum();
    let summary = RunSummary {
        vodstudio: crate::VERSION.into(),
        finished_unix: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        vod: project.vod.clone(),
        output_dir: project.root.clone(),
        work_dir: project.work.clone(),
        media,
        transcript: TranscriptInfo { model: transcript.model.clone(), segments: transcript.segments.len(), words },
        criteria: job.criteria.clone(),
        model: job.model.clone(),
        strategy: job.strategy.clone(),
        selection: report,
        moments: moments.len(),
        montage,
        outputs,
        stages: stages.times(),
    };
    write(&analysis.join(Project::RUN_REPORT), serde_json::to_string_pretty(&summary)?.as_bytes())?;
    stages.note(format!("Results are in {}", project.root.display()));
    events(JobEvent::Done);
    Ok((summary, moments))
}

fn export_timeline(timeline: &Timeline, format: TimelineFormat, path: &Path) -> Result<PathBuf> {
    let exporter = match format {
        TimelineFormat::Fcp7Xml => Fcp7Xml,
        TimelineFormat::Fcpxml => return Err(Error::NotImplemented("FCPXML export")),
        TimelineFormat::Edl => return Err(Error::NotImplemented("EDL export")),
        TimelineFormat::Otio => return Err(Error::NotImplemented("OTIO export")),
    };
    let path = path.with_extension(exporter.file_extension());
    let mut bytes = Vec::new();
    exporter.export(timeline, &mut bytes)?;
    write(&path, &bytes)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use std::process::Command;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::http::StatusCode;
    use serde_json::{Value, json};

    use super::*;
    use crate::llm::mock;
    use crate::llm::{ProviderConfig, ProviderKind};
    use crate::testutil;
    use crate::timeline::BumperSettings;
    use crate::transcript::{Segment, Word};

    /// A 150 s test video (320x240 at 30 fps, a tone) from ffmpeg's built-in encoders; `None` without ffmpeg.
    fn test_video(dir: &Path) -> Option<PathBuf> {
        let path = dir.join("clip.mp4");
        let status = Command::new("ffmpeg")
            .args(["-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=150"])
            .args(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=150"])
            .args(["-c:v", "mpeg4", "-c:a", "aac", "-shortest"])
            .arg(&path)
            .status();
        match status {
            Ok(s) if s.success() => Some(path),
            _ => {
                eprintln!("skipped: ffmpeg is needed to make the test video");
                None
            }
        }
    }

    /// Lines every 10 s from 0 to 140 s, words 0.5 s apart; the bridge line at 70 s.
    fn transcript() -> Transcript {
        let segments = (0..15)
            .map(|i| {
                let start = 10.0 * i as f64;
                let text = if i == 7 {
                    "we fell off the bridge again".to_string()
                } else {
                    format!("routine line {i} about nothing much")
                };
                let words: Vec<Word> = text
                    .split_whitespace()
                    .enumerate()
                    .map(|(k, w)| Word {
                        start: start + 0.5 * k as f64,
                        end: start + 0.5 * k as f64 + 0.4,
                        text: w.into(),
                        prob: 0.9,
                    })
                    .collect();
                Segment { start, end: words.last().unwrap().end, text, words, speaker: None }
            })
            .collect();
        Transcript { model: "test".into(), language: None, segments }
    }

    /// A model that picks the bridge line; `on_chat` runs on every request (to cancel mid-run).
    fn judge(on_chat: impl Fn() + Send + Sync + 'static) -> mock::Reply {
        Box::new(move |path, body| match path {
            "/api/show" => (StatusCode::OK, json!({"capabilities": ["completion"], "model_info": {}})),
            "/api/chat" => {
                on_chat();
                let text = body["messages"][1]["content"].as_str().unwrap_or_default();
                let verdict = if text.contains("bridge") {
                    json!({"score": 5, "category": "funny", "title": "Bridge", "setup_time": "", "payoff_time": "[0:01:10]",
                           "payoff_line": "we fell off the bridge again"})
                } else {
                    json!({"score": 1, "category": "none", "title": "", "setup_time": "", "payoff_time": "", "payoff_line": ""})
                };
                (
                    StatusCode::OK,
                    json!({"message": {"content": verdict.to_string()}, "prompt_eval_count": 500,
                    "eval_count": 30, "done_reason": "stop"}),
                )
            }
            _ => (StatusCode::NOT_FOUND, json!({"error": "no route"})),
        })
    }

    async fn provider(reply: mock::Reply) -> (Box<dyn LlmProvider>, mock::Recorded) {
        let (base, log) = mock::serve(reply).await;
        let cfg = ProviderConfig {
            name: "Ollama (local)".into(),
            kind: ProviderKind::Ollama,
            base_url: base,
            keychain_entry: None,
        };
        (cfg.connect(None).unwrap(), log)
    }

    fn job(vod: PathBuf) -> Job {
        Job {
            id: "test".into(),
            vod,
            criteria: Criteria::default_preset(),
            strategy: SelectionStrategy::default(),
            model: "ollama/judge:9b".parse().unwrap(),
            outputs: vec![
                OutputRequest::Transcript { format: TranscriptFormat::Srt },
                OutputRequest::Text { format: TextFormat::Markdown },
                OutputRequest::Selects { format: TimelineFormat::Fcp7Xml, gap_s: 1.0 },
                OutputRequest::Montage {
                    target_s: 300.0,
                    format: TimelineFormat::Fcp7Xml,
                    bumper: BumperSettings { source: BumperSource::None, length_s: 0.0, at_ends: false },
                    preview_render: false,
                },
            ],
        }
    }

    fn transcript_file(dir: &Path) -> PathBuf {
        let path = dir.join("transcript_in.json");
        std::fs::write(&path, transcript().export(TranscriptFormat::Json).unwrap()).unwrap();
        path
    }

    #[test]
    fn output_folders() {
        let abs = |p: &str| std::path::absolute(p).unwrap();
        let p = Project::plan(Path::new("videos/My Stream.mp4"), None, None);
        assert_eq!((p.root.clone(), p.work.clone()), (abs("videos/My Stream"), abs("videos/My Stream/Work")));
        assert_eq!(
            (p.edit(), p.analysis(), p.clips()),
            (p.root.join("Edit"), p.root.join("Analysis"), p.root.join("Clips"))
        );
        assert_eq!(p.stem(), "My Stream");
        let p = Project::plan(Path::new("a.mkv"), Some(Path::new("out")), Some(Path::new("cache/a")));
        assert_eq!((p.root, p.work), (PathBuf::from("out/a"), PathBuf::from("cache/a")));
    }

    #[test]
    fn run_requests_fill_in_defaults() {
        let req: RunRequest = serde_json::from_value(json!({
            "vod": "v.mp4",
            "criteria": Criteria::default_preset(),
            "model": {"provider": "ollama", "model": "m"},
            "outputs": [{"tier": "selects", "format": "fcp7_xml", "gap_s": 1.0}],
            "rank": {"min_score": 4},
        }))
        .unwrap();
        assert_eq!((req.temperature, req.speech.clone()), (0.2, TranscribeOptions::default()));
        assert_eq!((req.rank.min_score, req.rank.dedupe_s), (4, 25.0));
        assert_eq!(req.provider().unwrap().kind, ProviderKind::Ollama);
        let (job, opts) = req.into_parts();
        assert_eq!((job.outputs.len(), opts.output_base, opts.temperature), (1, None, 0.2));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_vod_runs_end_to_end_and_resumes() {
        let dir = testutil::scratch_dir("pipeline");
        let Some(vod) = test_video(&dir) else { return };
        let (provider, log) = provider(judge(|| ())).await;
        let opts = RunOptions { transcript: Some(transcript_file(&dir)), ..RunOptions::default() };
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let record = seen.clone();
        let events: Events = Arc::new(move |e| record.lock().unwrap().push(serde_json::to_value(&e).unwrap()));
        let (summary, moments) = run(&job(vod.clone()), provider.as_ref(), &opts, events).await.unwrap();

        // The output folder is named after the VOD, next to it; the stages' artifacts are in its Work folder.
        assert_eq!(summary.output_dir, std::path::absolute(dir.join("clip")).unwrap());
        assert_eq!(summary.work_dir, summary.output_dir.join("Work"));
        for name in [Project::PROBE, Project::TRANSCRIPT, Project::AUDIO, Project::ENVELOPE, Project::MOMENTS] {
            assert!(summary.work_dir.join(name).is_file(), "{name}");
        }
        let env = Envelope::load(&summary.work_dir.join(Project::ENVELOPE)).unwrap();
        assert!((env.db.len() as i64 - 15_000).abs() <= 5, "{}", env.db.len());

        // Windows at 0, 60 and 120 s; one moment (picked by two windows), cut on the 30 fps grid around its words.
        assert_eq!((summary.selection.windows, summary.moments), (3, 1));
        let cut = moments[0].pieces[0];
        assert!(cut.start <= 70.0 && cut.end >= 72.9 && cut.len() <= 25.5, "{cut:?}");
        assert!(((cut.start * 30.0) - (cut.start * 30.0).round()).abs() < 1e-6);

        // Timelines in Edit, lists and the transcript in Analysis.
        let rel: Vec<String> = summary
            .outputs
            .iter()
            .map(|p| p.strip_prefix(&summary.output_dir).unwrap().to_string_lossy().replace('\\', "/"))
            .collect();
        assert_eq!(
            rel,
            [
                "Analysis/transcript.srt",
                "Analysis/moments.md",
                "Edit/clip_selects.xml",
                "Edit/clip_montage.xml",
                "Analysis/moments.json"
            ]
        );
        for p in &summary.outputs {
            assert!(p.is_file(), "{}", p.display());
        }
        let xml = std::fs::read_to_string(&summary.outputs[3]).unwrap();
        assert!(xml.contains("<name>clip montage</name>") && xml.contains("<timebase>30</timebase>"));
        assert_eq!(summary.montage.as_ref().map(|m| m.moments), Some(1));
        assert!(!summary.output_dir.join("Clips").exists(), "Clips is made only when clips are asked for");

        // The report reads back, with the settings and stage times.
        let (report, listed) = load_results(&summary.output_dir).unwrap();
        assert_eq!((report.moments, listed.len(), report.criteria.id.as_str()), (1, 1, "default"));
        assert!(report.stages.iter().any(|s| s.stage == Stage::Select) && report.transcript.words > 0);

        let events: Vec<Value> = seen.lock().unwrap().clone();
        assert!(
            events.iter().any(|e| e["event"] == "progress" && e["stage"] == "extract_audio" && e["detail"].is_string())
        );
        assert!(events.iter().any(|e| e["event"] == "progress" && e["detail"] == "window 3 of 3"));
        assert!(events.iter().any(|e| e["event"] == "note"));
        assert_eq!(events.last().unwrap()["event"], "done");

        // Again: audio, signals and verdicts come from the Work folder.
        let calls = log.bodies("/api/chat").len();
        let wav_time = std::fs::metadata(summary.work_dir.join(Project::AUDIO)).unwrap().modified().unwrap();
        let opts = RunOptions { transcript: None, ..opts };
        let (again, _) = run(&job(vod), provider.as_ref(), &opts, Arc::new(|_| {})).await.unwrap();
        assert_eq!(log.bodies("/api/chat").len(), calls);
        assert_eq!(std::fs::metadata(again.work_dir.join(Project::AUDIO)).unwrap().modified().unwrap(), wav_time);
        assert_eq!(again.moments, 1);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_cancelled_run_resumes_where_it_stopped() {
        let dir = testutil::scratch_dir("pipeline_cancel");
        let Some(vod) = test_video(&dir) else { return };
        let cancel = CancelToken::new();
        let (stop, calls) = (cancel.clone(), Arc::new(AtomicUsize::new(0)));
        let counter = calls.clone();
        // Stop while the model answers the second window.
        let (provider, log) = provider(judge(move || {
            if counter.fetch_add(1, Ordering::SeqCst) == 1 {
                stop.cancel();
            }
        }))
        .await;
        let opts = RunOptions { transcript: Some(transcript_file(&dir)), cancel, ..RunOptions::default() };
        let err = run(&job(vod.clone()), provider.as_ref(), &opts, Arc::new(|_| {})).await.unwrap_err();
        assert!(matches!(err, Error::Cancelled), "{err}");
        assert_eq!(log.bodies("/api/chat").len(), 2);

        // The two answered windows were kept: a new run asks only for the third.
        let opts = RunOptions { transcript: None, cancel: CancelToken::new(), ..opts };
        let (summary, _) = run(&job(vod), provider.as_ref(), &opts, Arc::new(|_| {})).await.unwrap();
        assert_eq!((log.bodies("/api/chat").len(), summary.moments), (3, 1));
    }
}
