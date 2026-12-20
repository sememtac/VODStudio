//! What a run reports: its stages, their records in the run log, progress, and the time each took.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::project::Project;
use super::results::StageTime;
use crate::logging::{LogRecord, RecordKind, RecordSink, RunLog, error_chain};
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
}

impl Stages {
    pub(super) fn new(events: Events, log: RunLog) -> Self {
        Self { events, log, open: Arc::default(), times: Arc::default() }
    }

    pub(super) fn record(&self, stage: Option<Stage>, kind: RecordKind, message: impl Into<String>) {
        self.log.write(LogRecord::new(stage, kind, message));
    }

    pub(super) fn start(&self, stage: Stage) {
        self.record(Some(stage), RecordKind::Start, "started");
        self.open.lock().unwrap().push((stage, Instant::now()));
    }

    pub(super) fn finish(&self, stage: Stage) {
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
    #[cfg(feature = "whisper")]
    pub(super) fn detail_data(&self, stage: Stage, message: impl Into<String>, data: serde_json::Value) {
        self.log.write(LogRecord::new(Some(stage), RecordKind::Detail, message).with_data(data));
    }

    /// Something failed and the run goes on without it.
    pub(super) fn warn(&self, message: impl Into<String>) {
        self.record(self.current(), RecordKind::Warning, message);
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
