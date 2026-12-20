//! The job file: `<VOD name>.vodstudio` in a VOD's output folder, the one file its results reopen from. JSON: the
//! latest finished run's report (its settings included) and moments, and every run's log records, oldest first.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::logging::{self, LogRecord};
use crate::moments::Moment;
use crate::pipeline::RunSummary;
use crate::{Error, Result};

/// The job file's extension.
pub const EXTENSION: &str = "vodstudio";
const FORMAT: &str = "vodstudio-job";
/// The version this build writes; older ones are brought up to it when read. 2: log records (1: text lines).
const VERSION: u32 = 2;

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
    /// Every run's log records, oldest first; each run starts with a `start` record without a stage.
    #[serde(default)]
    pub records: Vec<LogRecord>,
}

impl Default for JobFile {
    fn default() -> Self {
        Self { format: FORMAT.into(), version: VERSION, summary: None, moments: vec![], records: vec![] }
    }
}

impl JobFile {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|source| Error::Io { path: path.into(), source })?;
        let bad = |message: String| Error::Parse { path: path.into(), message };
        let mut raw: serde_json::Value = serde_json::from_str(&text).map_err(|e| bad(e.to_string()))?;
        if raw["format"] != FORMAT {
            return Err(bad("not a VODStudio job file".into()));
        }
        let version = raw["version"].as_u64().ok_or_else(|| bad("no version".into()))?;
        if version > u64::from(VERSION) {
            return Err(bad(format!("job file version {version} needs a newer VODStudio")));
        }
        migrate(&mut raw, version);
        let job: Self = serde_json::from_value(raw).map_err(|e| bad(e.to_string()))?;
        check_moments(&job.moments).map_err(bad)?;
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
        logging::render(&self.records)
    }
}

/// Brings a job file written by an older build up to [`VERSION`], a version at a time, before it's parsed.
fn migrate(raw: &mut serde_json::Value, from: u64) {
    if from < 2 {
        // Version 1 kept the log as text lines.
        let lines: Vec<String> =
            raw.get_mut("log").and_then(|l| serde_json::from_value(l.take()).ok()).unwrap_or_default();
        raw["records"] = serde_json::to_value(logging::from_text(&lines)).unwrap_or_default();
        if let Some(fields) = raw.as_object_mut() {
            fields.remove("log");
        }
    }
    raw["version"] = VERSION.into();
}

/// Each moment has pieces with finite times in order, and no two share a rank.
fn check_moments(moments: &[Moment]) -> std::result::Result<(), String> {
    let mut ranks = std::collections::HashSet::new();
    for m in moments {
        if m.pieces.is_empty()
            || m.pieces.iter().any(|p| !p.start.is_finite() || !p.end.is_finite() || p.end <= p.start)
        {
            return Err(format!("moment #{}: pieces {:?}", m.rank, m.pieces));
        }
        if !ranks.insert(m.rank) {
            return Err(format!("two moments ranked #{}", m.rank));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil;

    #[test]
    fn saves_and_loads() {
        let path = testutil::scratch_dir("jobfile").join("clip.vodstudio");
        let records = vec![
            LogRecord { at: 100.0, ..LogRecord::new(None, logging::RecordKind::Start, "VODStudio run") },
            LogRecord { at: 101.5, ..LogRecord::new(None, logging::RecordKind::Note, "line") },
        ];
        let job = JobFile { records, ..JobFile::default() };
        job.save(&path).unwrap();
        let back = JobFile::load(&path).unwrap();
        assert_eq!((back.records, back.summary.is_none()), (job.records.clone(), true));
        assert!(!path.with_extension("vodstudio.part").exists());
        assert_eq!(
            job.log_text(),
            "=== 1970-01-01 00:01:40Z VODStudio run ===\n1970-01-01 00:01:41Z +     1.5s  line\n"
        );
        std::fs::write(&path, r#"{"format": "something-else", "version": 1}"#).unwrap();
        assert!(JobFile::load(&path).unwrap_err().to_string().contains("not a VODStudio job file"));
        std::fs::write(&path, r#"{"format": "vodstudio-job", "version": 99}"#).unwrap();
        assert!(JobFile::load(&path).unwrap_err().to_string().contains("needs a newer VODStudio"));
        let moment = |rank: u32, start: f64, end: f64| {
            let mut m = crate::timeline::tests::moment(rank, &[(start, end)]);
            m.rank = rank;
            m
        };
        let twice = JobFile { moments: vec![moment(1, 1.0, 2.0), moment(1, 3.0, 4.0)], ..JobFile::default() };
        twice.save(&path).unwrap();
        assert!(JobFile::load(&path).unwrap_err().to_string().contains("two moments ranked #1"));
        let backwards = JobFile { moments: vec![moment(1, 5.0, 2.0)], ..JobFile::default() };
        backwards.save(&path).unwrap();
        assert!(JobFile::load(&path).unwrap_err().to_string().contains("moment #1"));
    }

    #[test]
    fn reads_version_1() {
        let path = testutil::scratch_dir("jobfile_v1").join("clip.vodstudio");
        let v1 = serde_json::json!({
            "format": "vodstudio-job",
            "version": 1,
            "moments": [],
            "log": [
                "=== 2026-12-19 17:40:12Z VODStudio 0.1.0 run ===",
                "2026-12-19 17:40:13Z +     1.2s  [transcribe] started",
                "2026-12-19 17:40:15Z +     3.0s  Cancelled during transcribe",
            ],
        });
        std::fs::write(&path, v1.to_string()).unwrap();
        let job = JobFile::load(&path).unwrap();
        let kinds: Vec<_> = job.records.iter().map(|r| (r.stage, r.kind)).collect();
        use crate::pipeline::Stage;
        use logging::RecordKind::*;
        assert_eq!(kinds, [(None, Start), (Some(Stage::Transcribe), Start), (None, Warning)]);
        assert_eq!(job.version, 2);
        // Saved again, it's version 2 and reads back the same.
        job.save(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("\"version\": 2") && text.contains("\"records\"") && !text.contains("\"log\""));
        assert_eq!(JobFile::load(&path).unwrap().records, job.records);
    }
}
