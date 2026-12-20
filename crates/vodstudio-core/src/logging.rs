//! The run log: what a run did, step by step, with times, so it can be understood (and debugged) afterwards. Each
//! line is appended to `Work/run.log` as it's written (it survives a crash), passed to a sink (the app shows it
//! live) and kept for the job file, which holds every run's log. Whole transcripts and prompts stay out of it;
//! they're in the work files.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::{Error, Result};

/// Where each line also goes as it's written.
pub type LogSink = Arc<dyn Fn(&str) + Send + Sync>;

/// A handle to a run's log; cheap to clone, and a no-op when disabled.
#[derive(Clone, Default)]
pub struct RunLog {
    inner: Option<Arc<Inner>>,
}

struct Inner {
    path: PathBuf,
    file: Mutex<BufWriter<File>>,
    started: Instant,
    /// This run's lines.
    lines: Mutex<Vec<String>>,
    sink: Option<LogSink>,
}

impl std::fmt::Debug for RunLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("RunLog").field(&self.path()).finish()
    }
}

impl RunLog {
    /// Opens `path` for appending (creating its folder) and writes a header line; `sink` gets every line too.
    pub fn open(path: &Path, header: &str, sink: Option<LogSink>) -> Result<Self> {
        let io = |source| Error::Io { path: path.into(), source };
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|source| Error::Io { path: dir.into(), source })?;
        }
        let file = OpenOptions::new().create(true).append(true).open(path).map_err(io)?;
        let inner = Inner {
            path: path.into(),
            file: Mutex::new(BufWriter::new(file)),
            started: Instant::now(),
            lines: Mutex::default(),
            sink,
        };
        inner.write(&[format!("=== {} {header} ===", utc_now())], true);
        Ok(Self { inner: Some(Arc::new(inner)) })
    }

    pub fn disabled() -> Self {
        Self::default()
    }

    pub fn path(&self) -> Option<&Path> {
        self.inner.as_ref().map(|i| i.path.as_path())
    }

    /// This run's lines so far (its header first).
    pub fn lines(&self) -> Vec<String> {
        self.inner.as_ref().map(|i| i.lines.lock().unwrap().clone()).unwrap_or_default()
    }

    /// One line, stamped with the time and the seconds since the run started (more lines are indented under it).
    pub fn line(&self, text: impl AsRef<str>) {
        let Some(inner) = &self.inner else { return };
        let elapsed = inner.started.elapsed().as_secs_f64();
        let lines: Vec<String> =
            text.as_ref()
                .lines()
                .enumerate()
                .map(|(i, part)| {
                    if i == 0 {
                        format!("{} +{elapsed:>8.1}s  {part}", utc_now())
                    } else {
                        format!("{:>32}  {part}", "")
                    }
                })
                .collect();
        inner.write(&lines, false);
    }
}

impl Inner {
    fn write(&self, lines: &[String], header: bool) {
        {
            let mut f = self.file.lock().unwrap();
            if header {
                let _ = writeln!(f);
            }
            for line in lines {
                let _ = writeln!(f, "{line}");
            }
            let _ = f.flush();
        }
        self.lines.lock().unwrap().extend(lines.iter().cloned());
        if let Some(sink) = &self.sink {
            for line in lines {
                sink(line);
            }
        }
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

/// `2026-12-19 17:40:12Z`: the system clock in UTC.
pub fn utc_now() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (days, rest) = (secs / 86_400, secs % 86_400);
    let (y, m, d) = civil_from_days(days as i64);
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}Z", rest / 3600, rest / 60 % 60, rest % 60)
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
    }

    #[test]
    fn appends_stamped_lines_under_a_header() {
        let path = testutil::scratch_dir("runlog").join("logs/run.log");
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let sink = seen.clone();
        let log =
            RunLog::open(&path, "first", Some(Arc::new(move |l: &str| sink.lock().unwrap().push(l.into())))).unwrap();
        log.line("hello");
        log.line("two\nlines");
        // This run's lines, as the sink got them, for the job file.
        assert_eq!(log.lines().len(), 4);
        assert_eq!(*seen.lock().unwrap(), log.lines());
        let again = RunLog::open(&path, "second", None).unwrap();
        again.line("resumed");
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
        assert!(lines[0].starts_with("=== ") && lines[0].ends_with(" first ==="), "{}", lines[0]);
        assert!(lines[1].ends_with("s  hello") && lines[1].contains("Z +"), "{}", lines[1]);
        assert!(lines[2].ends_with("two") && lines[3].trim() == "lines");
        assert!(lines[4].ends_with(" second ===") && lines[5].ends_with("resumed"));
        RunLog::disabled().line("goes nowhere");
        assert_eq!(log.path(), Some(path.as_path()));
    }
}
