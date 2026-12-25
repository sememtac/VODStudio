//! What a run reports: its stages, their records in the run log, progress, and the time each took.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::project::Project;
use super::results::StageTime;
use crate::logging::{LogRecord, RecordKind, RecordSink, RunLog, error_chain};
use crate::resources::vodstudio_memory_mb;
use crate::senses::Lost;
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

/// Runs blocking work (ffmpeg, file crunching) off the async threads.
pub(super) async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
    tokio::task::spawn_blocking(f).await.map_err(|e| Error::Tool { tool: "worker".into(), message: e.to_string() })?
}

/// Writes what the stages do to the run log (which passes each record to the run's listener), reports their
/// progress and times them for the summary. Clones share all of it (for the blocking stages).
#[derive(Clone)]
pub(super) struct Stages {
    pub(super) events: Events,
    pub(super) log: RunLog,
    open: Arc<Mutex<Vec<(Stage, Instant)>>>,
    times: Arc<Mutex<Vec<StageTime>>>,
    lost: Arc<Mutex<Vec<Lost>>>,
    memory: Arc<MemoryWatch>,
}

/// VODStudio's memory, its speech worker's included (a local model runtime is a process of its own), sampled every
/// 200 ms on a thread that stops when the run's stages are dropped: the most since it was last asked.
struct MemoryWatch {
    peak_mb: AtomicU64,
    /// When the run started.
    started_mb: Option<u64>,
}

impl MemoryWatch {
    fn start() -> Arc<Self> {
        let watch = Arc::new(Self { peak_mb: AtomicU64::new(0), started_mb: vodstudio_memory_mb() });
        let weak = Arc::downgrade(&watch);
        std::thread::spawn(move || {
            while let Some(watch) = weak.upgrade() {
                if let Some(mb) = vodstudio_memory_mb() {
                    watch.peak_mb.fetch_max(mb, Ordering::Relaxed);
                }
                drop(watch);
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        });
        watch
    }

    /// The most memory used since the last call (at least what's used now), counting again from now on.
    fn take(&self) -> Option<u64> {
        let now = vodstudio_memory_mb().unwrap_or(0);
        Some(self.peak_mb.swap(now, Ordering::Relaxed).max(now)).filter(|mb| *mb > 0)
    }
}

impl Stages {
    pub(super) fn new(events: Events, log: RunLog) -> Self {
        Self {
            events,
            log,
            open: Arc::default(),
            times: Arc::default(),
            lost: Arc::default(),
            memory: MemoryWatch::start(),
        }
    }

    /// VODStudio's memory when the run started.
    pub(super) fn started_mb(&self) -> Option<u64> {
        self.memory.started_mb
    }

    pub(super) fn record(&self, stage: Option<Stage>, kind: RecordKind, message: impl Into<String>) {
        self.log.write(LogRecord::new(stage, kind, message));
    }

    pub(super) fn start(&self, stage: Stage) {
        self.record(Some(stage), RecordKind::Start, "started");
        self.memory.take();
        self.open.lock().unwrap().push((stage, Instant::now()));
    }

    pub(super) fn finish(&self, stage: Stage) {
        let started = {
            let mut open = self.open.lock().unwrap();
            open.iter().position(|(s, _)| *s == stage).map(|i| open.remove(i).1)
        };
        if let Some(at) = started {
            let seconds = at.elapsed().as_secs_f64();
            let peak_memory_mb = self.memory.take();
            self.times.lock().unwrap().push(StageTime { stage, seconds, peak_memory_mb });
            let memory = peak_memory_mb.map(|mb| format!("; VODStudio's memory peaked at {mb} MB")).unwrap_or_default();
            let data = serde_json::json!({ "seconds": seconds, "peak_memory_mb": peak_memory_mb });
            let done = LogRecord::new(Some(stage), RecordKind::Done, format!("done in {}{memory}", duration(seconds)));
            self.log.write(done.with_data(data));
        }
    }

    /// The stage failed and the run goes on without what it would have made: a sense lost (fold 18).
    pub(super) fn failed(&self, stage: Stage, why: &str) {
        let started = {
            let mut open = self.open.lock().unwrap();
            open.iter().position(|(s, _)| *s == stage).map(|i| open.remove(i).1)
        };
        let seconds = started.map_or(0.0, |at| at.elapsed().as_secs_f64());
        self.times.lock().unwrap().push(StageTime { stage, seconds, peak_memory_mb: self.memory.take() });
        let data = serde_json::json!({ "seconds": seconds, "failed": true });
        let done = LogRecord::new(Some(stage), RecordKind::Done, format!("failed after {}: {why}", duration(seconds)));
        self.log.write(done.with_data(data));
    }

    pub(super) fn progress(&self, stage: Stage, fraction: f32, detail: Option<String>) {
        (self.events)(JobEvent::Progress { stage, fraction, detail });
    }

    /// For the user (the app lists notes apart), about the stage running.
    pub(super) fn note(&self, message: impl Into<String>) {
        self.record(self.current(), RecordKind::Note, message);
    }

    /// For the log (the app shows it under its stage).
    pub(super) fn detail(&self, stage: Stage, message: impl Into<String>) {
        self.record(Some(stage), RecordKind::Detail, message);
    }

    /// A detail with the facts behind it, for tools.
    pub(super) fn detail_data(&self, stage: Stage, message: impl Into<String>, data: serde_json::Value) {
        self.log.write(LogRecord::new(Some(stage), RecordKind::Detail, message).with_data(data));
    }

    /// Something failed and the run goes on without it.
    pub(super) fn warn(&self, message: impl Into<String>) {
        self.record(self.current(), RecordKind::Warning, message);
    }

    /// A sense failed and the run goes on with the lines it has (fold 18): said as it happens, and kept for the
    /// run's summary.
    pub(super) fn lose(&self, sense: Lost) {
        self.warn(sense.notice());
        self.lost.lock().unwrap().push(sense);
    }

    /// The senses the run has gone without so far.
    pub(super) fn lost(&self) -> Vec<Lost> {
        self.lost.lock().unwrap().clone()
    }

    /// The stage that was running when the run stopped.
    pub(super) fn current(&self) -> Option<Stage> {
        self.open.lock().unwrap().last().map(|(s, _)| *s)
    }

    pub(super) fn times(&self) -> Vec<StageTime> {
        self.times.lock().unwrap().clone()
    }

    /// Records why a run stopped early, against the stage it stopped in.
    pub(super) fn stopped(&self, e: &Error) {
        match e {
            Error::Cancelled => self.record(self.current(), RecordKind::Warning, "cancelled"),
            e => self.record(self.current(), RecordKind::Error, error_chain(e)),
        }
    }
}

/// `1 moment`, `2 moments`.
pub(super) fn count(n: usize, thing: &str) -> String {
    format!("{n} {thing}{}", if n == 1 { "" } else { "s" })
}

/// A length of time for people: `4.2 s`, `3 min 05 s`, `1 h 02 min`.
pub(super) fn duration(seconds: f64) -> String {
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
pub(super) fn open_log(project: &Project, action: &str, events: &Events) -> Result<RunLog> {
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

pub(super) fn clock(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}
