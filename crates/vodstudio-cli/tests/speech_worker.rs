//! Transcription in a worker process: the CLI's own executable started with `--speech-worker`. Reads the first video
//! in `VODSTUDIO_TEST_MEDIA` and a speech model already in `VODSTUDIO_MODELS` (tests never download); skipped
//! without them. With `--features cuda`, on the GPU.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use vodstudio_core::cancel::CancelToken;
use vodstudio_core::media::MediaTools;
use vodstudio_core::models::{VAD_MODEL, installed, models_dir, whisper_model};
use vodstudio_core::moments::Span;
use vodstudio_core::resources::process_memory_mb;
use vodstudio_core::speech::worker::{Job, run, run_here};
use vodstudio_core::transcript::{AudioInput, TranscribeEvent, TranscribeOptions};

fn test_media() -> Option<PathBuf> {
    let dir = std::env::var_os("VODSTUDIO_TEST_MEDIA")?;
    let mut videos: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| ["mp4", "mkv", "mov"].contains(&e.to_string_lossy().as_ref())))
        .collect();
    videos.sort();
    videos.into_iter().next()
}

#[test]
fn transcribes_in_a_worker_and_gives_everything_back() {
    let Some(vod) = test_media() else {
        eprintln!("skipped: set VODSTUDIO_TEST_MEDIA to a folder with a VOD to run this test");
        return;
    };
    let dir = models_dir();
    let found = ["small-q5_1", "small", "base", "tiny"]
        .iter()
        .find_map(|id| whisper_model(id).ok().and_then(|m| installed(&dir, m).map(|p| (m.id, p))));
    let Some((id, model)) = found else {
        eprintln!("skipped: no speech model in {}", dir.display());
        return;
    };
    let tools = MediaTools::default();
    let info = tools.probe(&vod).unwrap();
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("speech_worker");
    std::fs::create_dir_all(&scratch).unwrap();
    let wav = scratch.join("audio.wav");
    tools.extract_audio(&info, &wav, Some(Span { start: 600.0, end: 660.0 }), &|_| (), &CancelToken::new()).unwrap();
    let options = TranscribeOptions {
        model: id.into(),
        language: Some("en".into()),
        vocabulary: vec![],
        use_gpu: cfg!(feature = "cuda"),
    };
    let job =
        Job { audio: AudioInput { path: wav, offset_s: 600.0 }, options, model, vad: installed(&dir, &VAD_MODEL) };
    let worker = Path::new(env!("CARGO_BIN_EXE_vodstudio"));

    let before = process_memory_mb();
    let seen = Mutex::new((false, 0usize, 0usize));
    let report = |e: TranscribeEvent<'_>| {
        let mut s = seen.lock().unwrap();
        match e {
            TranscribeEvent::Loaded { vad_failed, .. } => s.0 = vad_failed.is_none(),
            TranscribeEvent::Line { .. } => s.1 += 1,
            TranscribeEvent::Chunk { .. } => s.2 += 1,
            _ => {}
        }
    };
    let transcript = run(worker, &job, &report, &CancelToken::new()).unwrap();
    let words: usize = transcript.segments.iter().map(|s| s.words.len()).sum();
    let (loaded, lines, chunks) = *seen.lock().unwrap();
    assert!(loaded && chunks == 1 && lines == transcript.segments.len(), "{:?}", seen.lock().unwrap());
    assert!(words >= 20, "{words} words in a minute of stream");
    // The model lived in the worker: this process never held it.
    if let (Some(before), Some(after)) = (before, process_memory_mb()) {
        eprintln!("this process: {before} MB before the worker, {after} MB after");
        assert!(after < before + 50, "{before} -> {after} MB");
    }

    // Cancelled a second in: the worker is ended, well before the minute would have taken.
    let cancel = CancelToken::new();
    let stop = cancel.clone();
    let canceller = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(1));
        stop.cancel();
    });
    let started = Instant::now();
    let err = run(worker, &job, &|_| (), &cancel).unwrap_err();
    canceller.join().unwrap();
    assert!(matches!(err, vodstudio_core::Error::Cancelled), "{err}");
    assert!(started.elapsed() < Duration::from_secs(5), "{:?} to stop", started.elapsed());

    // Its host gone (the reports' pipe closed after the first): the worker stops at its next report.
    let mut child = Command::new(worker)
        .arg("--speech-worker")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    writeln!(child.stdin.take().unwrap(), "{}", serde_json::to_string(&job).unwrap()).unwrap();
    let mut reports = BufReader::new(child.stdout.take().unwrap());
    reports.read_line(&mut String::new()).unwrap();
    drop(reports);
    let gone = Instant::now();
    while child.try_wait().unwrap().is_none() && gone.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(100));
    }
    let ended = child.try_wait().unwrap();
    let _ = child.kill();
    assert!(ended.is_some(), "the worker kept going without its host");

    // A model that won't load: the worker's error comes back.
    let broken = Job { model: scratch.join("missing.bin"), ..job.clone() };
    let err = run(worker, &broken, &|_| (), &CancelToken::new()).unwrap_err().to_string();
    assert!(err.contains("speech worker") && err.contains("missing.bin"), "{err}");

    // In this process, the same job gives the same transcript (on the CPU, where whisper.cpp repeats itself exactly).
    if !cfg!(feature = "cuda") {
        let here = run_here(&job, &|_| (), &CancelToken::new()).unwrap();
        assert_eq!(here.segments, transcript.segments);
    }
}
