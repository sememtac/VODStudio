//! A VOD's output folder and the files in it.

use std::path::{Path, PathBuf};

use super::request::{RunOptions, RunRequest};
use crate::jobfile;
use crate::moments::Span;
use crate::{Error, Result};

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

pub(super) fn write(path: &Path, contents: &[u8]) -> Result<()> {
    std::fs::write(path, contents).map_err(|source| Error::Io { path: path.into(), source })
}

pub(super) fn create_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|source| Error::Io { path: dir.into(), source })
}

pub(super) fn open_project(request: &RunRequest, opts: &RunOptions) -> Result<Project> {
    Project::open(&request.vod, request.output_base.as_deref(), opts.work_dir.as_deref(), request.segment)
}
