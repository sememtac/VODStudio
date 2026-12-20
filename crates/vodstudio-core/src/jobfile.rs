//! The job file: `<VOD name>.vodstudio` in a VOD's output folder, the one file its results reopen from. JSON: the
//! latest finished run's report (its settings included) and moments, and the log of every run, oldest first.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::moments::Moment;
use crate::pipeline::RunSummary;
use crate::{Error, Result};

/// The job file's extension.
pub const EXTENSION: &str = "vodstudio";
const FORMAT: &str = "vodstudio-job";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobFile {
    /// `vodstudio-job`.
    pub format: String,
    pub version: u32,
    /// The latest finished run; `None` until one finishes.
    #[serde(default)]
    pub summary: Option<RunSummary>,
    #[serde(default)]
    pub moments: Vec<Moment>,
    /// Every run's log, oldest first, a line each.
    #[serde(default)]
    pub log: Vec<String>,
}

impl Default for JobFile {
    fn default() -> Self {
        Self { format: FORMAT.into(), version: 1, summary: None, moments: vec![], log: vec![] }
    }
}

impl JobFile {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|source| Error::Io { path: path.into(), source })?;
        let bad = |message: String| Error::Parse { path: path.into(), message };
        let job: Self = serde_json::from_str(&text).map_err(|e| bad(e.to_string()))?;
        if job.format != FORMAT {
            return Err(bad("not a VODStudio job file".into()));
        }
        Ok(job)
    }

    /// Writes it whole, through a temporary file, so a crash never leaves half a job file.
    pub fn save(&self, path: &Path) -> Result<()> {
        let part = path.with_extension(format!("{EXTENSION}.part"));
        let io = |source| Error::Io { path: path.into(), source };
        std::fs::write(&part, serde_json::to_vec_pretty(self)?).map_err(io)?;
        std::fs::rename(&part, path).map_err(io)
    }

    /// The log as text (what "Export log" writes).
    pub fn log_text(&self) -> String {
        let mut text = self.log.join("\n");
        text.push('\n');
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil;

    #[test]
    fn saves_and_loads() {
        let path = testutil::scratch_dir("jobfile").join("clip.vodstudio");
        let job = JobFile { log: vec!["=== run ===".into(), "line".into()], ..JobFile::default() };
        job.save(&path).unwrap();
        let back = JobFile::load(&path).unwrap();
        assert_eq!((back.log, back.summary.is_none()), (job.log.clone(), true));
        assert!(!path.with_extension("vodstudio.part").exists());
        assert_eq!(job.log_text(), "=== run ===\nline\n");
        std::fs::write(&path, r#"{"format": "something-else", "version": 1}"#).unwrap();
        assert!(JobFile::load(&path).unwrap_err().to_string().contains("not a VODStudio job file"));
    }
}
