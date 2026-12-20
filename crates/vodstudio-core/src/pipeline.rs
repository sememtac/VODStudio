//! Jobs: one VOD through the pipeline. Results go to the VOD's output folder (`<VOD name>/` with `Edit/`,
//! `Analysis/` and `Clips/`) and every stage's artifacts to its `Work/` folder, so a job resumes after a crash or a
//! cancel, and the agent API can run single stages. A run saves its results and log in the job file,
//! `<VOD name>.vodstudio`, at the output folder's root; its log is also appended to `Work/run.log` as it goes.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::cancel::CancelToken;
use crate::jobfile::{self, JobFile};
use crate::llm::{LlmProvider, ModelRef, ProviderConfig};
use crate::logging::{LogRecord, RecordKind, RecordSink, RunLog, error_chain};
use crate::media::{FrameRate, MediaInfo, MediaTools};
use crate::moments::{Moment, Span};
use crate::output::{OutputRequest, TextFormat, moments_csv, moments_markdown};
use crate::profile::Profile;
use crate::select::{MediaSignals, Selection, SelectionReport, WindowDone};
use crate::signals::Envelope;
use crate::timeline::{Bumper, BumperSource, Fcp7Xml, Timeline, TimelineExporter, TimelineFormat};
use crate::transcript::{TranscribeOptions, Transcript, TranscriptFormat};
use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Probe,
    /// Fetching speech models on first use.
    Download,
    ExtractAudio,
    Transcribe,
    Signals,
    Select,
    Export,
}

impl Stage {
    pub const ALL: [Self; 7] =
        [Self::Probe, Self::Download, Self::ExtractAudio, Self::Transcribe, Self::Signals, Self::Select, Self::Export];

    /// The stage's name in the run log.
    pub fn name(self) -> &'static str {
        match self {
            Self::Probe => "probe",
            Self::Download => "download",
            Self::ExtractAudio => "extract audio",
            Self::Transcribe => "transcribe",
            Self::Signals => "signals",
            Self::Select => "select",
            Self::Export => "export",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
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

#[derive(Debug, Clone, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(rename_all = "snake_case", tag = "event")]
pub enum JobEvent {
    /// What the run did, as it's written to the run log: stages starting and finishing, details, notes, warnings,
    /// errors.
    Record(LogRecord),
    /// How far a stage is (shown, not logged).
    Progress {
        stage: Stage,
        fraction: f32,
        /// Where it is, in words ("window 37 of 233").
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    /// A line of speech as it's recognized, in VOD time (shown, not logged).
    Heard { start: f64, text: String },
}

/// Where a run reports progress (the CLI prints it, the app shows it, the API streams it).
pub type Events = Arc<dyn Fn(JobEvent) + Send + Sync>;

/// A VOD's output folder, `<base>/<VOD name>/` (base: the VOD's own folder unless one is chosen). Results go to
/// the job file at its root, `Edit/` (timelines), `Analysis/` (transcript and moment lists) and `Clips/`; the
/// stages' artifacts to `Work/`, which the next run reuses and which is safe to delete.
#[derive(Debug, Clone, PartialEq)]
pub struct Project {
    pub vod: PathBuf,
    pub root: PathBuf,
    pub work: PathBuf,
    /// The part of the VOD it covers, in VOD time; `None` = all of it.
    pub segment: Option<Span>,
}

/// A segment as it's written into folder and file names: `0h19m00s-0h29m00s`.
pub fn segment_label(segment: Span) -> String {
    let hms = |t: f64| {
        let s = t.max(0.0) as u64;
        format!("{}h{:02}m{:02}s", s / 3600, s / 60 % 60, s % 60)
    };
    format!("{}-{}", hms(segment.start), hms(segment.end))
}

impl Project {
    pub const PROBE: &'static str = "probe.json";
    pub const TRANSCRIPT: &'static str = "transcript.json";
    pub const AUDIO: &'static str = "audio.wav";
    pub const ENVELOPE: &'static str = "envelope.f32";
    pub const MOMENTS: &'static str = "moments.json";
    /// In `Analysis/`: the run's settings, results summary and timings.
    /// In `Analysis/` of output folders written before job files.
    pub const RUN_REPORT: &'static str = "run.json";
    /// In `Work/`: every run's log, appended as it's written.
    pub const RUN_LOG: &'static str = "run.log";

    /// Where the folders go, without creating anything. `work` overrides the `Work/` folder.
    /// With a segment, the folder is `<VOD name> <segment>` (`clip 0h19m00s-0h29m00s`): a run of part of a VOD
    /// keeps its own job file, timelines and work files, apart from a run of all of it (and of other parts).
    pub fn plan(vod: &Path, base: Option<&Path>, work: Option<&Path>, segment: Option<Span>) -> Self {
        let vod = std::path::absolute(vod).unwrap_or_else(|_| vod.to_path_buf());
        let stem = vod.file_stem().map_or_else(|| "vod".into(), |s| s.to_string_lossy().into_owned());
        let base = base.map(Path::to_path_buf).unwrap_or_else(|| vod.parent().unwrap_or(Path::new(".")).to_path_buf());
        let name = match segment {
            Some(s) => format!("{stem} {}", segment_label(s)),
            None => stem,
        };
        let root = base.join(name);
        let work = match (work, segment) {
            (Some(w), Some(s)) => w.join(format!("segment {}", segment_label(s))),
            (Some(w), None) => w.to_path_buf(),
            (None, _) => root.join("Work"),
        };
        Self { vod, root, work, segment }
    }

    /// [`Project::plan`], creating the output and work folders.
    pub fn open(vod: &Path, base: Option<&Path>, work: Option<&Path>, segment: Option<Span>) -> Result<Self> {
        let project = Self::plan(vod, base, work, segment);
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
    /// `<folder name>.vodstudio` at the root: the results and log to reopen.
    pub fn job_file(&self) -> PathBuf {
        self.root.join(format!("{}.{}", self.name(), jobfile::EXTENSION))
    }

    /// The output folder's name: the VOD's, with the segment when there is one. Output files are named after it.
    pub fn name(&self) -> String {
        self.root.file_name().map_or_else(|| self.stem(), |n| n.to_string_lossy().into_owned())
    }

    pub fn stem(&self) -> String {
        self.vod.file_stem().map_or_else(|| "vod".into(), |s| s.to_string_lossy().into_owned())
    }
}

/// What a run needs besides its request: the machine's state, not settings.
#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    /// Where the stages' artifacts go; `None` = `Work/` in the output folder.
    pub work_dir: Option<PathBuf>,
    pub tools: MediaTools,
    pub cancel: CancelToken,
}

/// What a run does: a profile applied to a VOD, or a part of it. JSON: what the desktop app sends, `vodstudio job`
/// reads and the job file keeps, with the profile's fields next to the VOD's.
#[derive(Debug, Clone, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct RunRequest {
    pub vod: PathBuf,
    /// Only this part of the VOD (VOD time); none = all of it.
    #[serde(default)]
    pub segment: Option<Span>,
    /// Results go to `<output_base>/<VOD name>/`; none = next to the VOD.
    #[serde(default)]
    pub output_base: Option<PathBuf>,
    /// Use this transcript instead of transcribing (copied into `Work/`).
    #[serde(default)]
    pub transcript: Option<PathBuf>,
    /// Where speech models are kept; none = `VODSTUDIO_MODELS` or the OS's local data folder.
    #[serde(default)]
    pub models_dir: Option<PathBuf>,
    #[serde(flatten)]
    pub profile: Profile,
}

impl RunRequest {
    pub fn provider(&self) -> Result<ProviderConfig> {
        ProviderConfig::resolve(&self.profile.model.provider, self.profile.base_url.as_deref())
    }

    /// What keeps this request from running, a sentence each, as the app lists them (none: it can run). The
    /// profile is checked as a run tidies it.
    pub fn problems(&self) -> Vec<String> {
        let p = self.profile.tidy();
        let mut out = p.criteria.problems();
        let mut check = |ok: bool, problem: &str| {
            if !ok {
                out.push(problem.to_string());
            }
        };
        check(self.vod.is_file(), &format!("VOD not found: {}", self.vod.display()));
        if let Some(s) = self.segment {
            check(s.start >= 0.0 && s.end > s.start, "Part of VOD must end after it starts.");
        }
        match &self.transcript {
            Some(path) if path.as_os_str().is_empty() => check(false, "Choose a transcript file."),
            Some(path) => check(path.is_file(), &format!("Transcript file not found: {}", path.display())),
            None => check(
                crate::models::whisper_model(&p.speech.model).is_ok(),
                &format!("Unknown speech model {:?}.", p.speech.model),
            ),
        }
        check(!p.model.model.trim().is_empty(), "Pick a model.");
        check(self.provider().is_ok(), "Enter server address.");
        match &p.strategy {
            SelectionStrategy::WindowJudge { window_s, hop_s, picks_per_window } => {
                check(*window_s > 0.0 && *hop_s > 0.0, "Window length and step must be more than 0 s.");
                check(*picks_per_window >= 1, "Picks per window must be at least 1.");
            }
            SelectionStrategy::ChunkReader { .. } => {}
        }
        check((1..=5).contains(&p.rank.min_score), "Lowest score kept must be 1-5.");
        check(p.rank.dedupe_s >= 0.0, "Merge distance can't be negative.");
        check(p.trim.min_len_s < p.trim.max_len_s, "Shortest cut must be shorter than longest.");
        check(p.trim.lead_in_s >= 0.0 && p.trim.tail_s >= 0.0, "Lead-in and time kept after payoff can't be negative.");
        check((0.0..=2.0).contains(&p.temperature), "Temperature must be 0-2.");
        for o in &p.outputs {
            match o {
                OutputRequest::Montage { target_s, .. } => {
                    check(*target_s > 0.0, "Montage length must be more than 0 s.");
                    let highlights = p.criteria.categories.iter().any(|c| c.highlight);
                    check(
                        highlights || p.criteria.categories.is_empty(),
                        "Check at least one category as a highlight, or turn montage off: only highlights go in it.",
                    );
                }
                OutputRequest::Selects { gap_s, .. } => check(*gap_s >= 0.0, "Gap between selects can't be negative."),
                OutputRequest::Text { .. } | OutputRequest::Transcript { .. } => {}
            }
        }
        out
    }
}

/// Runs a [`RunRequest`]: connects to its model provider (local runtimes need no key) and runs it.
pub async fn run_request(req: RunRequest, events: Events, cancel: CancelToken) -> Result<(RunSummary, Vec<Moment>)> {
    let provider = req.provider()?.connect(None)?;
    run(&req, provider.as_ref(), &RunOptions { cancel, ..RunOptions::default() }, events).await
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct MontageSummary {
    pub moments: usize,
    pub airtime_s: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct TranscriptInfo {
    pub model: String,
    pub segments: usize,
    pub words: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct StageTime {
    pub stage: Stage,
    pub seconds: f64,
}

/// What a run did: its settings, results and timings. Kept in the job file.
#[derive(Debug, Clone, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct RunSummary {
    pub vodstudio: String,
    pub finished_unix: u64,
    pub vod: PathBuf,
    pub output_dir: PathBuf,
    pub work_dir: PathBuf,
    pub media: MediaInfo,
    pub transcript: TranscriptInfo,
    pub selection: SelectionReport,
    pub moments: usize,
    pub montage: Option<MontageSummary>,
    pub outputs: Vec<PathBuf>,
    pub stages: Vec<StageTime>,
    /// The run's settings, as a request that repeats it (missing in reports from before job files).
    #[serde(default)]
    pub request: Option<RunRequest>,
    /// The job file it's saved in.
    #[serde(default)]
    pub job_file: Option<PathBuf>,
}

/// A VOD's saved results: its job file, given as the file or as the output folder it's in. Output folders from
/// before job files (`Analysis/run.json` and `moments.json`; their `run.json` given as the file) still open.
pub fn load_results(path: &Path) -> Result<JobFile> {
    if path.is_file() {
        if path.file_name().is_some_and(|n| n == Project::RUN_REPORT) {
            let root = path.parent().and_then(Path::parent).unwrap_or(path);
            return load_legacy(root);
        }
        return JobFile::load(path);
    }
    let found = std::fs::read_dir(path)
        .map_err(|source| Error::Io { path: path.into(), source })?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.is_file() && p.extension().is_some_and(|e| e == jobfile::EXTENSION));
    match found {
        Some(job) => JobFile::load(&job),
        None => load_legacy(path),
    }
}

/// Results written before job files: `Analysis/run.json`, `moments.json` and `run.log`.
fn load_legacy(output_dir: &Path) -> Result<JobFile> {
    let read = |path: PathBuf| -> Result<serde_json::Value> {
        let text = std::fs::read_to_string(&path).map_err(|source| Error::Io { path: path.clone(), source })?;
        serde_json::from_str(&text).map_err(|e| Error::Parse { path, message: e.to_string() })
    };
    let analysis = output_dir.join("Analysis");
    let report = analysis.join(Project::RUN_REPORT);
    let (summary, moments) = (read(report.clone())?, read(analysis.join(Project::MOMENTS))?);
    let log = std::fs::read_to_string(analysis.join("run.log")).unwrap_or_default();
    JobFile::from_legacy(summary, moments, &log, &report)
}

/// Adds this run's records to the job file after the earlier runs' (and its results, when it finished).
fn save_job(path: &Path, results: Option<(&RunSummary, &[Moment])>, log: &RunLog) -> Result<()> {
    let mut job = JobFile::load(path).unwrap_or_default();
    job.records.extend(log.records());
    if let Some((summary, moments)) = results {
        job.summary = Some(summary.clone());
        job.moments = moments.to_vec();
    }
    job.save(path)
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

/// Writes what the stages do to the run log (which passes each record to the run's listener), reports their
/// progress and times them for the summary. Clones share all of it (for the blocking stages).
#[derive(Clone)]
struct Stages {
    events: Events,
    log: RunLog,
    open: Arc<Mutex<Vec<(Stage, Instant)>>>,
    times: Arc<Mutex<Vec<StageTime>>>,
}

impl Stages {
    fn new(events: Events, log: RunLog) -> Self {
        Self { events, log, open: Arc::default(), times: Arc::default() }
    }

    fn record(&self, stage: Option<Stage>, kind: RecordKind, message: impl Into<String>) {
        self.log.write(LogRecord::new(stage, kind, message));
    }

    fn start(&self, stage: Stage) {
        self.record(Some(stage), RecordKind::Start, "started");
        self.open.lock().unwrap().push((stage, Instant::now()));
    }

    fn finish(&self, stage: Stage) {
        let started = {
            let mut open = self.open.lock().unwrap();
            open.iter().position(|(s, _)| *s == stage).map(|i| open.remove(i).1)
        };
        if let Some(at) = started {
            let seconds = at.elapsed().as_secs_f64();
            self.times.lock().unwrap().push(StageTime { stage, seconds });
            self.record(Some(stage), RecordKind::Done, format!("done in {}", duration(seconds)));
        }
    }

    fn progress(&self, stage: Stage, fraction: f32, detail: Option<String>) {
        (self.events)(JobEvent::Progress { stage, fraction, detail });
    }

    /// For the user (the app lists notes apart), about the stage running.
    fn note(&self, message: impl Into<String>) {
        self.record(self.current(), RecordKind::Note, message);
    }

    /// For the log (the app shows it under its stage).
    fn detail(&self, stage: Stage, message: impl Into<String>) {
        self.record(Some(stage), RecordKind::Detail, message);
    }

    /// A detail with the facts behind it, for tools.
    fn detail_data(&self, stage: Stage, message: impl Into<String>, data: serde_json::Value) {
        self.log.write(LogRecord::new(Some(stage), RecordKind::Detail, message).with_data(data));
    }

    /// Something failed and the run goes on without it.
    fn warn(&self, message: impl Into<String>) {
        self.record(self.current(), RecordKind::Warning, message);
    }

    /// The stage that was running when the run stopped.
    fn current(&self) -> Option<Stage> {
        self.open.lock().unwrap().last().map(|(s, _)| *s)
    }

    fn times(&self) -> Vec<StageTime> {
        self.times.lock().unwrap().clone()
    }

    /// Records why a run stopped early, against the stage it stopped in.
    fn stopped(&self, e: &Error) {
        match e {
            Error::Cancelled => self.record(self.current(), RecordKind::Warning, "cancelled"),
            e => self.record(self.current(), RecordKind::Error, error_chain(e)),
        }
    }
}

/// `1 moment`, `2 moments`.
fn count(n: usize, thing: &str) -> String {
    format!("{n} {thing}{}", if n == 1 { "" } else { "s" })
}

/// A length of time for people: `4.2 s`, `3 min 05 s`, `1 h 02 min`.
fn duration(seconds: f64) -> String {
    let s = seconds.max(0.0);
    if s < 60.0 {
        format!("{s:.1} s")
    } else if s < 3600.0 {
        format!("{} min {:02} s", (s / 60.0) as u64, s as u64 % 60)
    } else {
        format!("{} h {:02} min", (s / 3600.0) as u64, s as u64 / 60 % 60)
    }
}

/// The run log in the project's `Work/` folder, its run started with the action's name; every record is also sent
/// to the run's listener.
fn open_log(project: &Project, action: &str, events: &Events) -> Result<RunLog> {
    let events = events.clone();
    let sink: RecordSink = Arc::new(move |r: &LogRecord| events(JobEvent::Record(r.clone())));
    let header = format!("VODStudio {} {action}", crate::VERSION);
    let log = RunLog::open(&project.path(Project::RUN_LOG), &header, Some(sink))?;
    let folders = format!(
        "VOD: {}\nOutput folder: {}\nWork folder: {}",
        project.vod.display(),
        project.root.display(),
        project.work.display()
    );
    log.write(LogRecord::new(None, RecordKind::Detail, folders));
    Ok(log)
}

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

/// One line about a judged window: its best verdict, the time it took and the tokens it used.
fn describe_window(w: &WindowDone<'_>) -> String {
    let j = w.judged;
    let verdict = match (&j.error, j.verdicts.iter().max_by_key(|v| v.score)) {
        (Some(e), _) => format!("no answer: {e}"),
        (None, Some(v)) if v.category != "none" => {
            format!("{} {} \"{}\" at {}", v.score, v.category, v.title, v.payoff_time)
        }
        (None, Some(v)) => format!("nothing ({})", v.score),
        (None, None) => "nothing".into(),
    };
    let took = match w.millis {
        Some(ms) => format!("{:.1} s", ms as f64 / 1000.0),
        None => "from an earlier run".into(),
    };
    let tokens = match (j.input_tokens, j.output_tokens) {
        (Some(i), Some(o)) => format!(", {i} + {o} tokens"),
        _ => String::new(),
    };
    format!(
        "window {} of {} ({}-{}): {verdict}; {took}{tokens}",
        w.index + 1,
        w.total,
        clock(w.window.start),
        clock(w.window.end)
    )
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

fn clock(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

fn open_project(request: &RunRequest, opts: &RunOptions) -> Result<Project> {
    Project::open(&request.vod, request.output_base.as_deref(), opts.work_dir.as_deref(), request.segment)
}

async fn prepare_with(project: Project, request: &RunRequest, opts: &RunOptions, stages: &Stages) -> Result<Prepared> {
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
                stages.note(format!(
                    "Using transcript of whole VOD from an earlier run ({}), cut to segment",
                    path.display()
                ));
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
    let model = models::whisper_model(&speech.model)?;
    let model_path = match models::installed(&dir, model) {
        Some(path) => path,
        None => {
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
    let device = if speech.use_gpu && cfg!(feature = "cuda") { "GPU" } else { "CPU" };
    let (wav, speech, st, cancel) = (wav.to_path_buf(), speech.clone(), stages.clone(), opts.cancel.clone());
    let transcript = blocking(move || {
        let loading = Instant::now();
        let mut recognizer = crate::speech::WhisperTranscriber::new(&model_path, model.id, speech.use_gpu)?;
        let vad = vad_path.and_then(|path| recognizer.load_vad(&path).map_err(|e| error_chain(&e)));
        // What was loaded, not only what was asked for.
        let checks = if vad.is_ok() { "voice activity detection" } else { "no voice activity detection" };
        let language = speech.language.as_deref().unwrap_or("detected");
        st.detail(
            Stage::Transcribe,
            format!(
                "whisper.cpp {} on {device}, {checks}, language {language}, {} names and words to expect; loaded in {}",
                model.id,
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
                let took = duration(seconds);
                let message = format!("{span}: {segments} lines, {words} words{notes}; {took}");
                st.detail_data(Stage::Transcribe, message, data)
            }
        };
        recognizer.transcribe(&AudioInput { path: wav, offset_s: offset }, &speech, &report, &cancel)
    })
    .await?;
    stages.detail(Stage::Transcribe, describe_transcript(&transcript));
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

/// One VOD through the whole pipeline: [`prepare`], then selection and the requested outputs. Stages whose
/// artifacts are already in `Work/` are skipped (the judge's log resumes window by window).
pub async fn run(
    request: &RunRequest,
    provider: &dyn LlmProvider,
    opts: &RunOptions,
    events: Events,
) -> Result<(RunSummary, Vec<Moment>)> {
    let problems = request.problems();
    if !problems.is_empty() {
        return Err(Error::Invalid(problems.join("\n")));
    }
    let project = open_project(request, opts)?;
    let job_file = project.job_file();
    // As the job file keeps it: the VOD's full path, the profile tidied.
    let request = RunRequest { vod: project.vod.clone(), profile: request.profile.tidy(), ..request.clone() };
    let stages = Stages::new(events.clone(), open_log(&project, "run", &events)?);
    stages.log.write(LogRecord::new(None, RecordKind::Detail, "Settings").with_data(serde_json::to_value(&request)?));
    let result = run_stages(&request, provider, opts, project, &stages).await;
    if let Err(e) = &result {
        let selecting = stages.current() == Some(Stage::Select);
        stages.stopped(e);
        if selecting {
            release(provider, &request.profile.model, &stages).await;
        }
        // What happened stays in the job file, even when the run didn't finish.
        if let Err(save) = save_job(&job_file, None, &stages.log) {
            stages.warn(format!("couldn't save {}: {}", job_file.display(), error_chain(&save)));
        }
    }
    result
}

/// The transcript a run of `project` reuses instead of transcribing: its own from an earlier run, or (for a
/// segment) one of the whole VOD (in its output folder under `output_base`), either made with `speech`.
pub fn reusable_transcript(
    project: &Project,
    speech: &TranscribeOptions,
    output_base: Option<&Path>,
    work_dir: Option<&Path>,
) -> Option<PathBuf> {
    let own = project.path(Project::TRANSCRIPT);
    let whole = project
        .segment
        .map(|_| Project::plan(&project.vod, output_base, work_dir, None))
        .map(|p| p.path(Project::TRANSCRIPT));
    [Some(own), whole].into_iter().flatten().filter(|p| p.is_file()).find(|p| {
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

/// Asks the model's runtime to free its memory now that selection is over.
async fn release(provider: &dyn LlmProvider, model: &ModelRef, stages: &Stages) {
    match provider.release(&model.model).await {
        Ok(true) => stages.detail(Stage::Select, format!("unloaded {model} (its memory is free again)")),
        Ok(false) => {}
        Err(e) => stages.warn(format!("couldn't unload {model}: {}", error_chain(&e))),
    }
}

async fn run_stages(
    request: &RunRequest,
    provider: &dyn LlmProvider,
    opts: &RunOptions,
    project: Project,
    stages: &Stages,
) -> Result<(RunSummary, Vec<Moment>)> {
    let profile = &request.profile;
    let Prepared { project, media, transcript, envelope, segment } =
        prepare_with(project, request, opts, stages).await?;
    let loudness = envelope.loudness();

    opts.cancel.check()?;
    stages.start(Stage::Select);
    let address = &provider.config().base_url;
    stages.note(format!("Finding moments with {} at {address} (first request loads it)", profile.model));
    let selection = Selection {
        criteria: &profile.criteria,
        provider,
        model: profile.model.clone(),
        strategy: profile.strategy.clone(),
        rank: profile.rank.clone(),
        trim: profile.trim.clone(),
        temperature: profile.temperature as f32,
        cancel: opts.cancel.clone(),
    };
    let signals = MediaSignals {
        loudness: Some(&loudness),
        envelope: Some(&envelope),
        frame_rate: media.video.as_ref().map(|v| v.frame_rate),
        // Cuts stay inside the segment when there is one.
        start_s: segment.map_or(0.0, |s| s.start),
        duration_s: segment.map_or(media.duration_s, |s| s.end),
    };
    // Whether the model was asked anything this time (else all verdicts came from an earlier run's log).
    let asked = std::sync::atomic::AtomicBool::new(false);
    let on_window = |w: WindowDone<'_>| {
        let done = w.index + 1;
        if w.millis.is_some() {
            asked.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if w.index == 0 {
            let context = w.context_tokens;
            stages.detail(Stage::Select, format!("{} windows to judge, {context} tokens of context each", w.total));
        }
        stages.detail(Stage::Select, describe_window(&w));
        let detail = Some(format!("window {done} of {}", w.total));
        stages.progress(Stage::Select, done as f32 / w.total.max(1) as f32, detail);
    };
    let (moments, report) = selection.run(&transcript, signals, Some(&project.work), &on_window).await?;
    write(&project.path(Project::MOMENTS), serde_json::to_string_pretty(&moments)?.as_bytes())?;
    let r = &report;
    stages.detail(
        Stage::Select,
        format!(
            "{} ({} without an answer), {}, {} at {}+, {} found in transcript, {} after merging; {} + {} \
             tokens",
            count(r.windows, "window"),
            r.failed_windows,
            count(r.verdicts, "verdict"),
            count(r.candidates, "candidate"),
            profile.rank.min_score,
            r.grounded,
            count(r.moments, "moment"),
            r.input_tokens,
            r.output_tokens
        ),
    );
    for u in &r.ungrounded {
        stages.detail(
            Stage::Select,
            format!(
                "not in transcript (window {}, {} {}): \"{}\"",
                clock(u.window),
                u.score,
                u.category,
                u.payoff_line
            ),
        );
    }
    if asked.into_inner() {
        release(provider, &profile.model, stages).await;
    }
    stages.finish(Stage::Select);

    stages.start(Stage::Export);
    let stem = project.name();
    let (edit, analysis) = (project.edit(), project.analysis());
    let rate = media.video.as_ref().map(|v| v.frame_rate).unwrap_or(FrameRate { num: 30, den: 1 });
    let (mut outputs, mut montage) = (vec![], None);
    for output in &profile.outputs {
        let path = match output {
            OutputRequest::Transcript { format } => {
                let ext = match format {
                    TranscriptFormat::Srt => "srt",
                    TranscriptFormat::Vtt => "vtt",
                    TranscriptFormat::Txt => "txt",
                    TranscriptFormat::Json => "json",
                };
                create_dir(&analysis)?;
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
                create_dir(&analysis)?;
                let path = analysis.join(format!("moments.{ext}"));
                write(&path, text.as_bytes())?;
                path
            }
            OutputRequest::Selects { format, gap_s } => {
                create_dir(&edit)?;
                let timeline = Timeline::selects(&format!("{stem} selects"), &media, &moments, *gap_s)?;
                export_timeline(&timeline, *format, &edit.join(format!("{stem}_selects.xml")))?
            }
            OutputRequest::Montage { target_s, format, bumper } => {
                let highlights: Vec<Moment> = moments.iter().filter(|m| m.highlight).cloned().collect();
                if highlights.is_empty() {
                    stages.note("No highlight moments, so no montage (only highlight categories go in it)");
                    continue;
                }
                let bumper_media = match &bumper.source {
                    BumperSource::None => None,
                    BumperSource::File { path } => {
                        let (tools, path) = (opts.tools.clone(), path.clone());
                        Some(blocking(move || tools.probe(&path)).await?)
                    }
                };
                let b = bumper_media.as_ref().map(|m| Bumper {
                    media: m,
                    length_s: bumper.length_s,
                    at_ends: bumper.at_ends,
                });
                create_dir(&edit)?;
                let timeline = Timeline::montage(&format!("{stem} montage"), &media, &highlights, *target_s, b)?;
                let n = timeline.markers.len();
                montage = Some(MontageSummary { moments: n, airtime_s: timeline.duration_s() });
                export_timeline(&timeline, *format, &edit.join(format!("{stem}_montage.xml")))?
            }
        };
        if !outputs.contains(&path) {
            outputs.push(path);
        }
    }
    for path in &outputs {
        stages.detail(Stage::Export, format!("wrote {}", path.strip_prefix(&project.root).unwrap_or(path).display()));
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
        selection: report,
        moments: moments.len(),
        montage,
        outputs,
        stages: stages.times(),
        request: Some(request.clone()),
        job_file: Some(project.job_file()),
    };
    let montage = match &summary.montage {
        Some(m) => format!("; montage runs {} with {}", clock(m.airtime_s), count(m.moments, "moment")),
        None => String::new(),
    };
    stages.note(format!("Saved results and log in {}", project.job_file().display()));
    stages.record(None, RecordKind::Done, format!("Finished: {}{montage}", count(summary.moments, "moment")));
    save_job(&project.job_file(), Some((&summary, &moments)), &stages.log)?;
    Ok((summary, moments))
}

fn export_timeline(timeline: &Timeline, format: TimelineFormat, path: &Path) -> Result<PathBuf> {
    let exporter = match format {
        TimelineFormat::Fcp7Xml => Fcp7Xml,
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
        Transcript { model: "test".into(), language: None, segments, ..Default::default() }
    }

    /// A model that picks the bridge line; `on_chat` runs on every request (to cancel mid-run).
    fn judge(on_chat: impl Fn() + Send + Sync + 'static) -> mock::Reply {
        Box::new(move |path, body| match path {
            "/api/show" => (StatusCode::OK, json!({"capabilities": ["completion"], "model_info": {}})),
            "/api/generate" => (StatusCode::OK, json!({"done": true, "done_reason": "unload"})),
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

    fn job(vod: PathBuf) -> RunRequest {
        let profile = Profile {
            model: "ollama/judge:9b".parse().unwrap(),
            outputs: vec![
                OutputRequest::Transcript { format: TranscriptFormat::Srt },
                OutputRequest::Text { format: TextFormat::Markdown },
                OutputRequest::Selects { format: TimelineFormat::Fcp7Xml, gap_s: 1.0 },
                OutputRequest::Montage {
                    target_s: 300.0,
                    format: TimelineFormat::Fcp7Xml,
                    bumper: BumperSettings { source: BumperSource::None, length_s: 0.0, at_ends: false },
                },
            ],
            ..Profile::default()
        };
        RunRequest { vod, segment: None, output_base: None, transcript: None, models_dir: None, profile }
    }

    fn transcript_file(dir: &Path) -> PathBuf {
        let path = dir.join("transcript_in.json");
        std::fs::write(&path, transcript().export(TranscriptFormat::Json).unwrap()).unwrap();
        path
    }

    #[test]
    fn output_folders() {
        let abs = |p: &str| std::path::absolute(p).unwrap();
        let p = Project::plan(Path::new("videos/My Stream.mp4"), None, None, None);
        assert_eq!((p.root.clone(), p.work.clone()), (abs("videos/My Stream"), abs("videos/My Stream/Work")));
        assert_eq!(
            (p.edit(), p.analysis(), p.clips()),
            (p.root.join("Edit"), p.root.join("Analysis"), p.root.join("Clips"))
        );
        assert_eq!(p.stem(), "My Stream");
        let p = Project::plan(Path::new("a.mkv"), Some(Path::new("out")), Some(Path::new("cache/a")), None);
        assert_eq!((p.root, p.work), (PathBuf::from("out/a"), PathBuf::from("cache/a")));
    }

    #[test]
    fn run_requests_fill_in_defaults() {
        // A request as job files kept it before profiles: criteria with an id and a name, no profile name.
        let mut criteria = serde_json::to_value(Profile::default().criteria).unwrap();
        criteria["id"] = json!("default");
        criteria["name"] = json!("Highlights");
        let req: RunRequest = serde_json::from_value(json!({
            "vod": "v.mp4",
            "criteria": criteria,
            "model": {"provider": "ollama", "model": "m"},
            "base_url": null,
            "outputs": [{"tier": "selects", "format": "fcp7_xml", "gap_s": 1.0}],
            "rank": {"min_score": 4},
        }))
        .unwrap();
        let p = &req.profile;
        assert_eq!((p.temperature, p.speech.clone(), p.name.as_str()), (0.2, TranscribeOptions::default(), ""));
        assert_eq!((p.rank.min_score, p.rank.dedupe_s, p.outputs.len()), (4, 25.0, 1));
        assert_eq!((&p.criteria, &req.output_base, req.segment), (&Profile::default().criteria, &None, None));
        assert_eq!(req.provider().unwrap().kind, ProviderKind::Ollama);
        // Written back, the profile's fields are still next to the VOD's.
        let back = serde_json::to_value(&req).unwrap();
        assert_eq!((back["model"]["model"].as_str(), back.get("profile")), (Some("m"), None));
    }

    #[tokio::test]
    async fn problems_are_listed_together() {
        let dir = testutil::scratch_dir("pipeline_problems");
        let mut r = job(dir.join("missing.mp4"));
        r.transcript = Some(PathBuf::new());
        r.profile.model.model = String::new();
        r.profile.criteria.categories.iter_mut().for_each(|c| c.highlight = false);
        r.profile.trim.max_len_s = r.profile.trim.min_len_s;
        r.profile.temperature = f64::NAN;
        let problems = r.problems();
        for words in
            ["VOD not found", "Choose a transcript file", "Pick a model", "highlight", "Shortest cut", "Temperature"]
        {
            assert!(problems.iter().any(|p| p.contains(words)), "{words}: {problems:?}");
        }
        assert_eq!(problems.len(), 6, "{problems:?}");
        // A server that isn't built in needs its address; a blank one is none.
        let mut r = job(dir.join("missing.mp4"));
        (r.profile.model.provider, r.profile.base_url) = ("custom".into(), Some(" ".into()));
        assert!(r.problems().iter().any(|p| p == "Enter server address."));
        // The run refuses it before making any folder.
        let provider = ProviderConfig::builtin("ollama").unwrap().connect(None).unwrap();
        let err = run(&r, provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap_err();
        assert!(err.to_string().contains("Enter server address."), "{err}");
        assert!(!dir.join("missing").exists());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_vod_runs_end_to_end_and_resumes() {
        let dir = testutil::scratch_dir("pipeline");
        let Some(vod) = test_video(&dir) else { return };
        let (provider, log) = provider(judge(|| ())).await;
        let request = RunRequest { transcript: Some(transcript_file(&dir)), ..job(vod.clone()) };
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let record = seen.clone();
        let events: Events = Arc::new(move |e| record.lock().unwrap().push(serde_json::to_value(&e).unwrap()));
        let (summary, moments) = run(&request, provider.as_ref(), &RunOptions::default(), events).await.unwrap();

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
            ["Analysis/transcript.srt", "Analysis/moments.md", "Edit/clip_selects.xml", "Edit/clip_montage.xml"]
        );
        for p in &summary.outputs {
            assert!(p.is_file(), "{}", p.display());
        }
        let xml = std::fs::read_to_string(&summary.outputs[3]).unwrap();
        assert!(xml.contains("<name>clip montage</name>") && xml.contains("<timebase>30</timebase>"));
        assert_eq!(summary.montage.as_ref().map(|m| m.moments), Some(1));
        assert!(!summary.output_dir.join("Clips").exists(), "Clips is made only when clips are asked for");

        // The job file reads back (given as the file or its folder), with the settings and stage times.
        let saved = load_results(&summary.output_dir).unwrap();
        let (report, listed) = (saved.summary.clone().unwrap(), saved.moments.clone());
        let name = report.request.as_ref().map(|r| r.profile.name.clone());
        assert_eq!((report.moments, listed.len(), name), (1, 1, Some(Profile::default().name)));
        assert!(report.stages.iter().any(|s| s.stage == Stage::Select) && report.transcript.words > 0);

        let events: Vec<Value> = seen.lock().unwrap().clone();
        assert!(
            events.iter().any(|e| e["event"] == "progress" && e["stage"] == "extract_audio" && e["detail"].is_string())
        );
        assert!(events.iter().any(|e| e["event"] == "progress" && e["detail"] == "window 3 of 3"));
        let records: Vec<Value> = events.iter().filter(|e| e["event"] == "record").cloned().collect();
        assert!(records.iter().any(|e| e["kind"] == "note"));
        let details = |stage: &str| -> Vec<String> {
            let of_stage = records.iter().filter(|e| e["kind"] == "detail" && e["stage"] == stage);
            of_stage.map(|e| e["message"].as_str().unwrap().to_string()).collect()
        };
        assert!(details("select").iter().any(|m| m.starts_with("window 2 of 3 (0:01:00-0:03:00): 5 funny \"Bridge\"")));
        assert_eq!(details("export").len(), 4);

        // The job file has the records as they were sent: the settings, every stage, each window, and the model
        // was let go after selection; Work/run.log has them as text.
        let job_file = summary.output_dir.join("clip.vodstudio");
        assert_eq!(summary.job_file.as_deref(), Some(job_file.as_path()));
        assert_eq!(load_results(&job_file).unwrap().records, saved.records);
        let sent: Vec<Value> = records
            .iter()
            .map(|e| {
                let mut e = e.clone();
                e.as_object_mut().unwrap().remove("event");
                e
            })
            .collect();
        assert_eq!(serde_json::to_value(&saved.records).unwrap(), Value::Array(sent));
        let text = saved.log_text();
        assert!(std::fs::read_to_string(summary.work_dir.join(Project::RUN_LOG)).unwrap().contains(&text));
        for needle in [
            "VODStudio",
            "run ===",
            "\"criteria\"",
            "[probe] done in",
            "[select] window 3 of 3",
            "[select] unloaded ollama/judge:9b",
        ] {
            assert!(text.contains(needle), "{needle} in\n{text}");
        }
        assert_eq!(log.bodies("/api/generate"), [json!({"model": "judge:9b", "keep_alive": 0})]);
        let request = summary.request.as_ref().unwrap();
        assert_eq!((request.vod.as_path(), request.profile.model.model.as_str()), (summary.vod.as_path(), "judge:9b"));
        let last = events.last().unwrap();
        assert_eq!((&last["event"], &last["kind"], last.get("stage")), (&json!("record"), &json!("done"), None));

        // Again: audio, signals and verdicts come from the Work folder.
        let calls = log.bodies("/api/chat").len();
        let wav_time = std::fs::metadata(summary.work_dir.join(Project::AUDIO)).unwrap().modified().unwrap();
        let (again, _) = run(&job(vod), provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
        assert_eq!(log.bodies("/api/chat").len(), calls);
        assert_eq!(log.bodies("/api/generate").len(), 1, "nothing judged, nothing to unload");
        assert_eq!(std::fs::metadata(again.work_dir.join(Project::AUDIO)).unwrap().modified().unwrap(), wav_time);
        assert_eq!(again.moments, 1);
    }

    #[test]
    fn a_segment_gets_its_own_folder() {
        let seg = Span { start: 3600.0, end: 5430.5 };
        assert_eq!(segment_label(seg), "1h00m00s-1h30m30s");
        let p = Project::plan(Path::new("v/My Stream.mp4"), None, None, Some(seg));
        assert!(
            p.root.ends_with("v/My Stream 1h00m00s-1h30m30s") && p.work.ends_with("My Stream 1h00m00s-1h30m30s/Work")
        );
        assert_eq!(p.job_file().file_name().unwrap(), "My Stream 1h00m00s-1h30m30s.vodstudio");
        let shared = Project::plan(Path::new("a.mkv"), None, Some(Path::new("cache")), Some(seg));
        assert!(shared.work.ends_with("cache/segment 1h00m00s-1h30m30s"), "{}", shared.work.display());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_segment_runs_on_its_own() {
        let dir = testutil::scratch_dir("pipeline_segment");
        let Some(vod) = test_video(&dir) else { return };
        let (provider, log) = provider(judge(|| ())).await;
        let segment = Span { start: 60.0, end: 150.0 };
        let request = RunRequest { transcript: Some(transcript_file(&dir)), segment: Some(segment), ..job(vod) };
        let (summary, moments) =
            run(&request, provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();

        // Its own folder and job file, apart from a run of the whole VOD.
        assert_eq!(summary.output_dir, std::path::absolute(dir.join("clip 0h01m00s-0h02m30s")).unwrap());
        assert!(summary.output_dir.join("clip 0h01m00s-0h02m30s.vodstudio").is_file());
        assert!(summary.output_dir.join("Edit/clip 0h01m00s-0h02m30s_montage.xml").is_file());
        assert!(!dir.join("clip").exists());
        // Only the segment was read: its 90 s of audio, windows from its first line (60 and 120 s), in VOD time.
        let env = Envelope::load(&summary.work_dir.join(Project::ENVELOPE)).unwrap();
        assert!((env.db.len() as i64 - 9_000).abs() <= 5, "{}", env.db.len());
        assert_eq!((summary.selection.windows, log.bodies("/api/chat").len()), (2, 2));
        assert_eq!(moments.len(), 1);
        let cut = moments[0].pieces[0];
        assert!(cut.start >= 60.0 && cut.start <= 70.0 && cut.end <= 150.0, "{cut:?}");
        assert_eq!(summary.request.unwrap().segment, Some(segment));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn only_highlights_go_in_the_montage() {
        let dir = testutil::scratch_dir("pipeline_review");
        let Some(vod) = test_video(&dir) else { return };
        let (provider, _) = provider(judge(|| ())).await;
        let mut request = RunRequest { transcript: Some(transcript_file(&dir)), ..job(vod) };
        request.profile.criteria.categories.iter_mut().find(|c| c.id == "funny").unwrap().highlight = false;
        let (summary, moments) =
            run(&request, provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
        // Found and listed for review, in the selects, but not in a montage.
        assert_eq!((moments.len(), moments[0].highlight), (1, false));
        assert!(summary.montage.is_none());
        let edit = summary.output_dir.join("Edit");
        assert!(!edit.join("clip_montage.xml").exists() && edit.join("clip_selects.xml").is_file());
        let log = load_results(&summary.job_file.unwrap()).unwrap().log_text();
        assert!(log.contains("No highlight moments, so no montage"), "{log}");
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
        let request = RunRequest { transcript: Some(transcript_file(&dir)), ..job(vod.clone()) };
        let opts = RunOptions { cancel, ..RunOptions::default() };
        let err = run(&request, provider.as_ref(), &opts, Arc::new(|_| {})).await.unwrap_err();
        assert!(matches!(err, Error::Cancelled), "{err}");
        assert_eq!(log.bodies("/api/chat").len(), 2);

        // The two answered windows were kept: a new run asks only for the third.
        let (summary, _) = run(&job(vod), provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
        assert_eq!((log.bodies("/api/chat").len(), summary.moments), (3, 1));
        // The job file keeps the first run's records, which say where it stopped; the model was let go then too.
        let saved = load_results(&summary.job_file.unwrap()).unwrap();
        let cancelled = LogRecord::new(Some(Stage::Select), RecordKind::Warning, "cancelled");
        assert!(
            saved
                .records
                .iter()
                .any(|r| (r.stage, r.kind, &r.message) == (cancelled.stage, cancelled.kind, &cancelled.message))
        );
        assert_eq!(saved.records.iter().filter(|r| r.is_run_start()).count(), 2);
        assert_eq!(log.bodies("/api/generate").len(), 2);
    }
}
