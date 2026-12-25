//! What a run did, and the job file that keeps it.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::project::Project;
use super::request::RunRequest;
use super::stages::Stage;
use crate::jobfile::{self, JobFile};
use crate::logging::RunLog;
use crate::media::MediaInfo;
use crate::moments::Moment;
use crate::select::SelectionReport;
use crate::senses::Lost;
use crate::{Error, Result};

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
    /// VODStudio's own memory at its most during the stage (a local model runtime's is apart).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_memory_mb: Option<u64>,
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
    /// The senses the run went without, wholly or in part (fold 18): what its results don't stand on.
    #[serde(default)]
    pub lost: Vec<Lost>,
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
pub(super) fn save_job(path: &Path, results: Option<(&RunSummary, &[Moment])>, log: &RunLog) -> Result<()> {
    let mut job = JobFile::load(path).unwrap_or_default();
    job.records.extend(log.records());
    if let Some((summary, moments)) = results {
        job.summary = Some(summary.clone());
        job.moments = moments.to_vec();
    }
    job.save(path)
}
