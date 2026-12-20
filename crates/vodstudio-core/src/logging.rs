//! The run log: what a run did, as records (when, which stage, what kind, what happened), so it can be followed
//! live and understood afterwards. Each record is appended to `Work/run.log` as a line of text when it's written
//! (it survives a crash), passed to a sink (the app shows it live) and kept for the job file, which holds every
//! run's records. Whole transcripts and prompts stay out of it; they're in the work files.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::pipeline::Stage;
use crate::{Error, Result};

/// One thing a run did or noticed. A run's records start with a `start` record without a stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
pub struct LogRecord {
    /// When, in seconds since 1970-01-01 UTC, to the millisecond (so it reads back from JSON exactly).
    pub at: f64,
    /// The stage it's about; none: the run as a whole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<Stage>,
    pub kind: RecordKind,
    pub message: String,
    /// The facts behind the message, for tools (the run's settings, for one).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[ts(type = "unknown")]
    pub data: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ts_rs::TS)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum RecordKind {
    /// A stage began; without a stage, a run.
    Start,
    /// What a stage just did: a chunk transcribed, a window judged.
    Detail,
    /// For the user: what's reused, what's downloading, where the results went.
    Note,
    /// Something failed and the run went on without it, or the run was cancelled.
    Warning,
    /// Why the run stopped.
    Error,
    /// A stage finished; without a stage, a run.
    Done,
}

impl LogRecord {
    pub fn new(stage: Option<Stage>, kind: RecordKind, message: impl Into<String>) -> Self {
        Self { at: unix_now(), stage, kind, message: message.into(), data: None }
    }

    pub fn with_data(self, data: serde_json::Value) -> Self {
        Self { data: Some(data), ..self }
    }

    /// Whether it starts a run.
    pub fn is_run_start(&self) -> bool {
        self.kind == RecordKind::Start && self.stage.is_none()
    }

    /// `[stage] warning: message`, then the data as JSON on the lines under it.
    pub fn text(&self) -> String {
        let mut text = self.stage.map(|s| format!("[{}] ", s.name())).unwrap_or_default();
        match self.kind {
            RecordKind::Warning => text.push_str("warning: "),
            RecordKind::Error => text.push_str("error: "),
            _ => {}
        }
        text.push_str(&self.message);
        if let Some(data) = &self.data {
            text.push('\n');
            text.push_str(&serde_json::to_string_pretty(data).unwrap_or_default());
        }
        text
    }

    /// As `Work/run.log` has it: `2026-12-19 17:40:12Z +    12.3s  ` (UTC, seconds since `run_start`) before the
    /// text, its further lines indented under it; a run's start is a `=== time message ===` header.
    pub fn stamped(&self, run_start: f64) -> String {
        if self.is_run_start() {
            return format!("=== {} {} ===", utc(self.at), self.message);
        }
        let elapsed = (self.at - run_start).max(0.0);
        let mut lines = vec![];
        for (i, part) in self.text().lines().enumerate() {
            lines.push(if i == 0 {
                format!("{} +{elapsed:>8.1}s  {part}", utc(self.at))
            } else {
                format!("{INDENT}{part}")
            });
        }
        lines.join("\n")
    }
}

/// What a record's further lines start with in the text.
const INDENT: &str = "                                  ";

/// Records as text, each run under its header after a blank line: what "Export log" writes.
pub fn render(records: &[LogRecord]) -> String {
    let mut out = String::new();
    let mut run_start = records.first().map_or(0.0, |r| r.at);
    for r in records {
        if r.is_run_start() {
            run_start = r.at;
            if !out.is_empty() {
                out.push('\n');
            }
        }
        out.push_str(&r.stamped(run_start));
        out.push('\n');
    }
    out
}

/// Records from a log written as text lines (job files before version 2, and `Analysis/run.log` of results from
/// before job files), as [`LogRecord::stamped`] writes them; a line that doesn't parse becomes a note.
pub fn from_text(lines: &[String]) -> Vec<LogRecord> {
    let mut records: Vec<LogRecord> = vec![];
    let mut run_start = 0.0;
    for line in lines {
        if let Some(header) = line.strip_prefix("=== ").and_then(|l| l.strip_suffix(" ===")) {
            let (at, message) = match header.split_at_checked(UTC_LEN).and_then(|(t, m)| Some((parse_utc(t)?, m))) {
                Some((at, message)) => (at, message.trim()),
                None => (run_start, header),
            };
            run_start = at;
            records.push(LogRecord { at, ..LogRecord::new(None, RecordKind::Start, message) });
        } else if let (Some(more), Some(last)) = (line.strip_prefix(INDENT), records.last_mut()) {
            last.message.push('\n');
            last.message.push_str(more);
        } else if !line.trim().is_empty() {
            // `2026-12-19 17:40:12Z +    12.3s  [stage] text`, the time to a tenth from the run's start.
            let stamp = line.split_at_checked(UTC_LEN).and_then(|(t, rest)| {
                let (elapsed, text) = rest.strip_prefix(" +")?.split_once("s  ")?;
                let at = if run_start > 0.0 { run_start + elapsed.trim().parse::<f64>().ok()? } else { parse_utc(t)? };
                Some((to_ms(at), text))
            });
            let (at, text) = stamp.unwrap_or((run_start, line.as_str()));
            records.push(LogRecord { at, ..classify(text) });
        }
    }
    records
}

/// A record from a text log's line: its stage from `[name]`, its kind from a `warning:` or `error:` mark or (in
/// version 1, which had none) from the words.
fn classify(text: &str) -> LogRecord {
    let staged = text.strip_prefix('[').and_then(|t| t.split_once("] ")).and_then(|(name, rest)| {
        let stage = Stage::ALL.into_iter().find(|s| s.name() == name)?;
        Some((stage, rest))
    });
    let (stage, message) = match staged {
        Some((stage, rest)) => (Some(stage), rest),
        None => (None, text),
    };
    if let Some(message) = message.strip_prefix("warning: ") {
        return LogRecord::new(stage, RecordKind::Warning, message);
    }
    if let Some(message) = message.strip_prefix("error: ") {
        return LogRecord::new(stage, RecordKind::Error, message);
    }
    let kind = if message == "started" {
        RecordKind::Start
    } else if ["done in ", "Finished", "Prepared"].iter().any(|p| message.starts_with(p)) {
        RecordKind::Done
    } else if message.starts_with("Failed") {
        RecordKind::Error
    } else if ["Cancelled", "Couldn't", "no voice activity detection"].iter().any(|p| message.starts_with(p)) {
        RecordKind::Warning
    } else if stage.is_some() || ["VOD: ", "Settings: "].iter().any(|p| message.starts_with(p)) {
        RecordKind::Detail
    } else {
        RecordKind::Note
    };
    LogRecord::new(stage, kind, message)
}

/// Where each record also goes as it's written.
pub type RecordSink = Arc<dyn Fn(&LogRecord) + Send + Sync>;

/// A handle to a run's log; cheap to clone, and a no-op when disabled.
#[derive(Clone, Default)]
pub struct RunLog {
    inner: Option<Arc<Inner>>,
}

struct Inner {
    path: PathBuf,
    /// When the run started: the text counts seconds from it.
    started: f64,
    /// The file and this run's records, under one lock so both keep the order records came in.
    written: Mutex<(BufWriter<File>, Vec<LogRecord>)>,
    sink: Option<RecordSink>,
}

impl std::fmt::Debug for RunLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("RunLog").field(&self.path()).finish()
    }
}

impl RunLog {
    /// Opens `path` for appending (creating its folder) and starts a run with a `start` record saying `header`;
    /// `sink` gets every record too.
    pub fn open(path: &Path, header: &str, sink: Option<RecordSink>) -> Result<Self> {
        let io = |source| Error::Io { path: path.into(), source };
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|source| Error::Io { path: dir.into(), source })?;
        }
        let file = OpenOptions::new().create(true).append(true).open(path).map_err(io)?;
        let start = LogRecord::new(None, RecordKind::Start, header);
        let inner =
            Inner { path: path.into(), started: start.at, written: Mutex::new((BufWriter::new(file), vec![])), sink };
        inner.write(start);
        Ok(Self { inner: Some(Arc::new(inner)) })
    }

    pub fn disabled() -> Self {
        Self::default()
    }

    pub fn path(&self) -> Option<&Path> {
        self.inner.as_ref().map(|i| i.path.as_path())
    }

    /// This run's records so far (its start first).
    pub fn records(&self) -> Vec<LogRecord> {
        self.inner.as_ref().map(|i| i.written.lock().unwrap().1.clone()).unwrap_or_default()
    }

    pub fn write(&self, record: LogRecord) {
        if let Some(inner) = &self.inner {
            inner.write(record);
        }
    }
}

impl Inner {
    fn write(&self, record: LogRecord) {
        let mut written = self.written.lock().unwrap();
        let (file, records) = &mut *written;
        if record.is_run_start() {
            let _ = writeln!(file);
        }
        let _ = writeln!(file, "{}", record.stamped(self.started));
        let _ = file.flush();
        if let Some(sink) = &self.sink {
            sink(&record);
        }
        records.push(record);
    }
}

/// An error with its causes: `cannot access x: Access is denied. (os error 5)`.
pub fn error_chain(e: &(dyn std::error::Error + 'static)) -> String {
    let mut text = e.to_string();
    let mut source = e.source();
    while let Some(s) = source {
        let part = s.to_string();
        if !text.contains(&part) {
            text = format!("{text}: {part}");
        }
        source = s.source();
    }
    text
}

/// Seconds since 1970-01-01 UTC, from the system clock, to the millisecond.
pub fn unix_now() -> f64 {
    to_ms(SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()))
}

/// Seconds rounded to the millisecond. Up to 2^53 ms (year 287,396), JSON gives back exactly this number: it's
/// printed with at most three decimals, and parsing divides an exact integer by an exact power of ten. Full
/// precision isn't kept that way: 17-digit numbers can come back a bit off.
fn to_ms(seconds: f64) -> f64 {
    (seconds * 1000.0).round() / 1000.0
}

/// `2026-12-19 17:40:12Z` is this long.
const UTC_LEN: usize = 20;

/// `2026-12-19 17:40:12Z`: a time in seconds since 1970-01-01, in UTC.
pub fn utc(at: f64) -> String {
    let secs = at.max(0.0) as u64;
    let (days, rest) = (secs / 86_400, secs % 86_400);
    let (y, m, d) = civil_from_days(days as i64);
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}Z", rest / 3600, rest / 60 % 60, rest % 60)
}

/// The inverse of [`utc`] (to the second).
fn parse_utc(text: &str) -> Option<f64> {
    let (date, time) = text.strip_suffix('Z')?.split_once(' ')?;
    let numbers = |s: &str, sep: char| -> Option<[i64; 3]> {
        let mut parts = s.splitn(3, sep).map(|p| p.parse::<i64>().ok());
        Some([parts.next()??, parts.next()??, parts.next()??])
    };
    let ([y, m, d], [h, min, s]) = (numbers(date, '-')?, numbers(time, ':')?);
    let days = days_from_civil(y, u32::try_from(m).ok()?, u32::try_from(d).ok()?);
    Some((days * 86_400 + h * 3600 + min * 60 + s) as f64)
}

/// Days since 1970-01-01 to (year, month, day), proleptic Gregorian (Howard Hinnant's algorithm).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// The inverse of [`civil_from_days`].
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let (era, yoe) = (y.div_euclid(400), y.rem_euclid(400));
    let doy = (153 * ((i64::from(m) + 9) % 12) + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil;

    #[test]
    fn dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_723), (2024, 1, 1));
        assert_eq!(civil_from_days(20_806), (2026, 12, 19));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
        for days in [-1, 0, 59, 11_016, 20_806, 50_000] {
            let (y, m, d) = civil_from_days(days);
            assert_eq!(days_from_civil(y, m, d), days);
        }
        assert_eq!(utc(1_797_702_012.7), "2026-12-19 17:40:12Z");
        assert_eq!(parse_utc("2026-12-19 17:40:12Z"), Some(1_797_702_012.0));
        assert_eq!(parse_utc("2026-12-19"), None);
        // Record times read back from JSON exactly (at full precision, this one came back a bit off).
        for at in [1_797_800_553.910_382_5, 1_797_800_553.999_6, unix_now()] {
            let at = to_ms(at);
            assert_eq!(serde_json::from_str::<f64>(&serde_json::to_string(&at).unwrap()).unwrap(), at);
        }
    }

    #[test]
    fn writes_records_as_text_under_a_header() {
        let path = testutil::scratch_dir("runlog").join("logs/run.log");
        let seen = Arc::new(Mutex::new(Vec::<LogRecord>::new()));
        let sink = seen.clone();
        let log =
            RunLog::open(&path, "first", Some(Arc::new(move |r: &LogRecord| sink.lock().unwrap().push(r.clone()))))
                .unwrap();
        log.write(LogRecord::new(Some(Stage::Transcribe), RecordKind::Detail, "hello"));
        log.write(LogRecord::new(None, RecordKind::Warning, "two\nlines"));
        log.write(LogRecord::new(None, RecordKind::Note, "Settings").with_data(serde_json::json!({"a": 1})));
        // This run's records, as the sink got them, for the job file.
        assert_eq!(log.records().len(), 4);
        assert_eq!(*seen.lock().unwrap(), log.records());
        let again = RunLog::open(&path, "second", None).unwrap();
        again.write(LogRecord::new(Some(Stage::Select), RecordKind::Error, "connection refused"));
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
        assert!(lines[0].starts_with("=== ") && lines[0].ends_with(" first ==="), "{}", lines[0]);
        assert!(lines[1].ends_with("s  [transcribe] hello") && lines[1].contains("Z +"), "{}", lines[1]);
        assert!(lines[2].ends_with("s  warning: two") && lines[3] == format!("{INDENT}lines"));
        assert!(lines[4].ends_with("s  Settings") && lines[5].trim() == "{" && lines[6].trim() == "\"a\": 1");
        assert!(lines[8].ends_with(" second ===") && lines[9].ends_with("s  [select] error: connection refused"));
        RunLog::disabled().write(LogRecord::new(None, RecordKind::Note, "goes nowhere"));
        assert_eq!(log.path(), Some(path.as_path()));

        // The text reads back as the same records (data stays text there), each run under its header.
        let mut all = log.records();
        all.extend(again.records());
        let back = from_text(&text.lines().map(str::to_string).collect::<Vec<_>>());
        assert_eq!(back.len(), all.len());
        for (b, a) in back.iter().zip(&all) {
            assert_eq!((b.stage, b.kind), (a.stage, a.kind), "{}", a.text());
            // The header's time is to the second, the others' a tenth from it.
            assert!((b.at - a.at).abs() < 1.1, "{} vs {}", b.at, a.at);
        }
        assert_eq!(back[2].message, "two\nlines");
        assert_eq!(render(&all).lines().filter(|l| l.is_empty()).count(), 1);
    }

    #[test]
    fn reads_version_1_log_lines() {
        let lines: Vec<String> = [
            "=== 2026-12-19 17:40:12Z VODStudio 0.1.0 run ===",
            "2026-12-19 17:40:12Z +     0.0s  VOD: clip.mp4",
            "                                  Output folder: out",
            "2026-12-19 17:40:13Z +     1.2s  [extract audio] started",
            "2026-12-19 17:40:15Z +     2.9s  [transcribe] chunk 1 of 1 (0:00:00-0:01:00): 9 lines",
            "2026-12-19 17:40:16Z +     4.0s  [transcribe] done in 2.8 s",
            "2026-12-19 17:40:17Z +     5.0s  Failed during select: connection refused",
            "not a log line",
        ]
        .map(String::from)
        .to_vec();
        let records = from_text(&lines);
        let kinds: Vec<RecordKind> = records.iter().map(|r| r.kind).collect();
        use RecordKind::*;
        assert_eq!(kinds, [Start, Detail, Start, Detail, Done, Error, Note]);
        assert_eq!((records[0].at, records[0].message.as_str()), (1_797_702_012.0, "VODStudio 0.1.0 run"));
        assert_eq!(records[1].message, "VOD: clip.mp4\nOutput folder: out");
        assert_eq!((records[2].stage, records[2].at), (Some(Stage::ExtractAudio), 1_797_702_013.2));
        assert_eq!(records[3].message, "chunk 1 of 1 (0:00:00-0:01:00): 9 lines");
        assert_eq!((records[6].message.as_str(), records[6].at), ("not a log line", 1_797_702_012.0));
    }
}
