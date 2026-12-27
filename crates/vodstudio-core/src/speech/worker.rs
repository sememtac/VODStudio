//! Transcription in a process of its own. A host (the CLI, the app) calls [`host`] first thing: started with
//! [`WORKER_FLAG`], it serves one job ([`serve`]) and exits; otherwise the transcription it runs goes to workers, its
//! own executable started again ([`run`]). The job goes in on stdin, and the worker's reports come back on stdout, one
//! JSON object a line, the transcript last. Everything transcription took (the model, whisper.cpp's state, on the GPU
//! the CUDA driver's share) goes back when the worker exits, and a whisper.cpp abort (a CUDA error, alignment
//! outgrowing its memory) ends the worker, not the host; a worker whose host is gone stops at its next report.
//! Without a host (tests), [`run_here`] transcribes in this process.

use std::ffi::OsStr;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::{Drops, WhisperTranscriber};
use crate::cancel::CancelToken;
use crate::models::SpeechFile;
use crate::transcript::{AudioInput, TranscribeEvent, TranscribeOptions, Transcriber, Transcript};
use crate::{Error, Result};

/// The argument that starts a host's executable as a speech worker.
pub const WORKER_FLAG: &str = "--speech-worker";

/// The executable transcription runs in: the host's own, once [`host`] has run.
static WORKER: OnceLock<PathBuf> = OnceLock::new();

/// What a host's `main` calls first: started with [`WORKER_FLAG`], it serves a job and returns the exit code;
/// otherwise transcription from this process runs in workers (this executable, started again), and `None`.
pub fn host() -> Option<i32> {
    if std::env::args_os().nth(1).as_deref() == Some(OsStr::new(WORKER_FLAG)) {
        return Some(serve());
    }
    if let Ok(exe) = std::env::current_exe() {
        let _ = WORKER.set(exe);
    }
    None
}

/// The executable that serves as a speech worker, once a host has said so.
pub fn worker() -> Option<&'static Path> {
    WORKER.get().map(PathBuf::as_path)
}

/// What a worker transcribes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub audio: AudioInput,
    /// `options.model` names the model (an official file's id or a fine-tune's), which picks how words are timed.
    pub options: TranscribeOptions,
    /// The model's file.
    pub model: PathBuf,
    /// Voice activity detection's model; none: lines aren't checked for speech.
    pub vad: Option<PathBuf>,
}

/// What a worker writes, one a line: what it reports as it works ([`TranscribeEvent`]), then the transcript, or why
/// there's none.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "report", rename_all = "snake_case")]
enum Report {
    Loaded {
        seconds: f64,
        vad_failed: Option<String>,
    },
    Progress {
        done: f32,
    },
    Line {
        start: f64,
        text: String,
    },
    Language {
        code: String,
        confidence: f32,
        probes: usize,
    },
    Chunk {
        index: usize,
        chunks: usize,
        start: f64,
        end: f64,
        seconds: f64,
        segments: usize,
        words: usize,
        drops: Drops,
        redone: bool,
        speech_s: Option<f64>,
        #[serde(default)]
        heard_again: usize,
    },
    Done {
        transcript: Transcript,
    },
    Failed {
        message: String,
    },
}

impl From<TranscribeEvent<'_>> for Report {
    fn from(event: TranscribeEvent<'_>) -> Self {
        match event {
            TranscribeEvent::Loaded { seconds, vad_failed } => {
                Report::Loaded { seconds, vad_failed: vad_failed.map(str::to_string) }
            }
            TranscribeEvent::Progress(done) => Report::Progress { done },
            TranscribeEvent::Line { start, text } => Report::Line { start, text: text.into() },
            TranscribeEvent::Language { code, confidence, probes } => {
                Report::Language { code: code.into(), confidence, probes }
            }
            TranscribeEvent::Chunk {
                index,
                chunks,
                start,
                end,
                seconds,
                segments,
                words,
                drops,
                redone,
                speech_s,
                heard_again,
            } => Report::Chunk {
                index,
                chunks,
                start,
                end,
                seconds,
                segments,
                words,
                drops,
                redone,
                speech_s,
                heard_again,
            },
        }
    }
}

impl Report {
    /// Passes what it reports on to `report`.
    fn relay(&self, report: &(dyn Fn(TranscribeEvent<'_>) + Sync)) {
        report(match self {
            Report::Loaded { seconds, vad_failed } => {
                TranscribeEvent::Loaded { seconds: *seconds, vad_failed: vad_failed.as_deref() }
            }
            Report::Progress { done } => TranscribeEvent::Progress(*done),
            Report::Line { start, text } => TranscribeEvent::Line { start: *start, text },
            Report::Language { code, confidence, probes } => {
                TranscribeEvent::Language { code, confidence: *confidence, probes: *probes }
            }
            &Report::Chunk {
                index,
                chunks,
                start,
                end,
                seconds,
                segments,
                words,
                drops,
                redone,
                speech_s,
                heard_again,
            } => TranscribeEvent::Chunk {
                index,
                chunks,
                start,
                end,
                seconds,
                segments,
                words,
                drops,
                redone,
                speech_s,
                heard_again,
            },
            Report::Done { .. } | Report::Failed { .. } => return,
        })
    }
}

/// Transcribes `job` in this process: loads the model and voice activity detection's, then recognizes. What a worker
/// runs, and runs without a host.
pub fn run_here(job: &Job, report: &(dyn Fn(TranscribeEvent<'_>) + Sync), cancel: &CancelToken) -> Result<Transcript> {
    let loading = Instant::now();
    let id = &job.options.model;
    let timing = SpeechFile::parse(id)?.timing(&job.model);
    let mut recognizer = WhisperTranscriber::new(&job.model, id, timing, job.options.use_gpu)?;
    let vad_failed = job.vad.as_ref().and_then(|path| recognizer.load_vad(path).err()).map(|e| e.to_string());
    report(TranscribeEvent::Loaded { seconds: loading.elapsed().as_secs_f64(), vad_failed: vad_failed.as_deref() });
    recognizer.transcribe(&job.audio, &job.options, report, cancel)
}

/// The worker's side: a [`Job`] from stdin, its reports to stdout, the transcript last. The exit code says whether
/// it worked.
pub fn serve() -> i32 {
    let send = |report: &Report| {
        let Ok(line) = serde_json::to_string(report) else { return };
        let mut out = std::io::stdout().lock();
        // Its host is gone (closed, or ended): nobody wants the rest.
        if writeln!(out, "{line}").and_then(|()| out.flush()).is_err() {
            std::process::exit(3);
        }
    };
    let mut line = String::new();
    let job = match std::io::stdin().read_line(&mut line) {
        Ok(_) => serde_json::from_str::<Job>(&line).map_err(|e| format!("not a job: {e}")),
        Err(e) => Err(e.to_string()),
    };
    let job = match job {
        Ok(job) => job,
        Err(message) => {
            send(&Report::Failed { message });
            return 2;
        }
    };
    let relay = |event: TranscribeEvent<'_>| send(&Report::from(event));
    match run_here(&job, &relay, &CancelToken::new()) {
        Ok(transcript) => {
            send(&Report::Done { transcript });
            0
        }
        Err(e) => {
            send(&Report::Failed { message: e.to_string() });
            1
        }
    }
}

/// Transcribes `job` in a worker: `program` started with [`WORKER_FLAG`], what it reports passed on to `report`.
/// Cancel ends the worker; a worker that ends without a transcript is an error with the end of what it wrote to
/// stderr.
pub fn run(
    program: &Path,
    job: &Job,
    report: &(dyn Fn(TranscribeEvent<'_>) + Sync),
    cancel: &CancelToken,
) -> Result<Transcript> {
    let fail = |message: String| Error::Tool { tool: "speech worker".into(), message };
    let mut command = Command::new(program);
    command.arg(WORKER_FLAG).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW: no console window of its own.
        command.creation_flags(0x0800_0000);
    }
    let mut child = command.spawn().map_err(|e| fail(format!("can't start {}: {e}", program.display())))?;
    let _counted = crate::resources::count_worker(child.id());
    let (Some(mut stdin), Some(stdout), Some(mut stderr)) =
        (child.stdin.take(), child.stdout.take(), child.stderr.take())
    else {
        let _ = child.kill();
        return Err(fail("its pipes didn't open".into()));
    };
    // A worker that ends before reading it says why below.
    let _ = writeln!(stdin, "{}", serde_json::to_string(job)?);
    drop(stdin);
    // Its stderr, read alongside (a full pipe would stall it): the end of it explains a failure.
    let errors = std::thread::spawn(move || {
        let mut text = String::new();
        let _ = stderr.read_to_string(&mut text);
        text
    });
    let child = Arc::new(Mutex::new(child));
    let finished = Arc::new(AtomicBool::new(false));
    let watcher = {
        let (child, finished, stop) = (child.clone(), finished.clone(), cancel.flag());
        std::thread::spawn(move || {
            while !finished.load(Ordering::Relaxed) {
                if stop.load(Ordering::Relaxed) {
                    let _ = child.lock().unwrap_or_else(PoisonError::into_inner).kill();
                    return;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        })
    };
    let mut outcome = None;
    for line in BufReader::new(stdout).lines() {
        let Ok(line) = line else { break };
        match serde_json::from_str::<Report>(&line) {
            Ok(Report::Done { transcript }) => outcome = Some(Ok(transcript)),
            Ok(Report::Failed { message }) => outcome = Some(Err(fail(message))),
            Ok(report_line) => report_line.relay(report),
            // Not a report: something else in the worker wrote to stdout.
            Err(_) => {}
        }
    }
    finished.store(true, Ordering::Relaxed);
    let _ = watcher.join();
    let status = child.lock().unwrap_or_else(PoisonError::into_inner).wait();
    let errors = errors.join().unwrap_or_default();
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    outcome.unwrap_or_else(|| {
        let ended = status.map_or_else(|e| e.to_string(), |s| s.to_string());
        let errors = errors.trim();
        let tail = errors.char_indices().rev().nth(1500).map_or(errors, |(i, _)| &errors[i..]);
        Err(fail(if tail.is_empty() {
            format!("ended without a transcript ({ended})")
        } else {
            format!("ended without a transcript ({ended}): {tail}")
        }))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_go_through_json_and_back() {
        let seen = Mutex::new(vec![]);
        let keep = |event: TranscribeEvent<'_>| seen.lock().unwrap().push(format!("{event:?}"));
        let drops = Drops { loops: 2, ..Drops::default() };
        let events = [
            TranscribeEvent::Loaded { seconds: 0.5, vad_failed: Some("no file") },
            TranscribeEvent::Progress(0.25),
            TranscribeEvent::Line { start: 12.5, text: "hello there" },
            TranscribeEvent::Language { code: "en", confidence: 0.9, probes: 3 },
            TranscribeEvent::Chunk {
                index: 0,
                chunks: 1,
                start: 0.0,
                end: 600.0,
                seconds: 70.0,
                segments: 3,
                words: 9,
                drops,
                redone: false,
                speech_s: Some(400.0),
                heard_again: 1,
            },
        ];
        for event in events {
            let line = serde_json::to_string(&Report::from(event)).unwrap();
            serde_json::from_str::<Report>(&line).unwrap().relay(&keep);
        }
        let expected: Vec<String> = events.iter().map(|e| format!("{e:?}")).collect();
        assert_eq!(*seen.lock().unwrap(), expected);
    }
}
