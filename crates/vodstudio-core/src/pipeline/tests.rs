use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::http::StatusCode;
use serde_json::{Value, json};

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::*;
use crate::cancel::CancelToken;
use crate::llm::mock;
use crate::llm::{ProviderConfig, ProviderKind};
use crate::logging::{LogRecord, RecordKind};
use crate::moments::Span;
use crate::output::{OutputRequest, TextFormat};
use crate::profile::Profile;
use crate::senses::{Lead, Sense};
use crate::signals::Envelope;
use crate::testutil;
use crate::timeline::BumperSettings;
use crate::timeline::{BumperSource, TimelineFormat};
use crate::transcript::{Provenance, TranscribeOptions, Transcript, TranscriptFormat};
use crate::transcript::{Segment, Word};

/// A 150 s test video (320x240 at 30 fps, a tone) from ffmpeg's built-in encoders; `None` without ffmpeg.
fn test_video(dir: &Path) -> Option<PathBuf> {
    let path = dir.join("clip.mp4");
    let status = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=150"])
        .args(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=150"])
        .args(["-c:v", "mpeg4", "-c:a", "aac", "-shortest"])
        .arg(&path)
        .status();
    match status {
        Ok(s) if s.success() => Some(path),
        _ => {
            eprintln!("skipped: ffmpeg is needed to make the test video");
            None
        }
    }
}

/// Lines every 10 s from 0 to 140 s, words 0.5 s apart; the bridge line at 70 s.
fn transcript() -> Transcript {
    let segments = (0..15)
        .map(|i| {
            let start = 10.0 * i as f64;
            let text = if i == 7 {
                "we fell off the bridge again".to_string()
            } else {
                format!("routine line {i} about nothing much")
            };
            let words: Vec<Word> = text
                .split_whitespace()
                .enumerate()
                .map(|(k, w)| Word {
                    start: start + 0.5 * k as f64,
                    end: start + 0.5 * k as f64 + 0.4,
                    text: w.into(),
                    prob: 0.9,
                })
                .collect();
            Segment { start, end: words.last().unwrap().end, text, words, speaker: None }
        })
        .collect();
    Transcript { model: "test".into(), language: None, segments, ..Default::default() }
}

/// A model that picks the bridge line; `on_chat` runs on every request (to cancel mid-run).
fn judge(on_chat: impl Fn() + Send + Sync + 'static) -> mock::Reply {
    Box::new(move |path, body| match path {
        "/api/show" => (StatusCode::OK, json!({"capabilities": ["completion"], "model_info": {}})),
        "/api/generate" => (StatusCode::OK, json!({"done": true, "done_reason": "unload"})),
        "/api/chat" => {
            on_chat();
            let text = body["messages"][1]["content"].as_str().unwrap_or_default();
            let verdict = if text.contains("bridge") {
                json!({"score": 5, "category": "funny", "title": "Bridge", "setup_time": "", "payoff_time": "[0:01:10]",
                       "payoff_line": "we fell off the bridge again"})
            } else {
                json!({"score": 1, "category": "none", "title": "", "setup_time": "", "payoff_time": "", "payoff_line": ""})
            };
            (
                StatusCode::OK,
                json!({"message": {"content": verdict.to_string()}, "prompt_eval_count": 500,
                "eval_count": 30, "done_reason": "stop"}),
            )
        }
        _ => (StatusCode::NOT_FOUND, json!({"error": "no route"})),
    })
}

async fn provider(reply: mock::Reply) -> (Box<dyn LlmProvider>, mock::Recorded) {
    let (base, log) = mock::serve(reply).await;
    let cfg = ProviderConfig {
        name: "Ollama (local)".into(),
        kind: ProviderKind::Ollama,
        base_url: base,
        keychain_entry: None,
    };
    (cfg.connect(None).unwrap(), log)
}

fn job(vod: PathBuf) -> RunRequest {
    let profile = Profile {
        model: "ollama/judge:9b".parse().unwrap(),
        outputs: vec![
            OutputRequest::Transcript { format: TranscriptFormat::Srt },
            OutputRequest::Text { format: TextFormat::Markdown },
            OutputRequest::Selects { format: TimelineFormat::Fcp7Xml, gap_s: 1.0 },
            OutputRequest::Montage {
                target_s: 300.0,
                format: TimelineFormat::Fcp7Xml,
                bumper: BumperSettings { source: BumperSource::None, length_s: 0.0, at_ends: false },
            },
        ],
        // The mock judges answer one moment a window.
        strategy: SelectionStrategy::WindowJudge { window_s: 120.0, hop_s: 60.0, picks_per_window: 1 },
        ..Profile::default()
    };
    RunRequest { vod, job_name: None, segment: None, output_base: None, transcript: None, models_dir: None, profile }
}

/// `judge` in a runtime whose models read pictures (or, not `sees`, don't): shown frames it says a test card is on
/// screen, and on a second look (a line marked `>>`) it agrees.
fn two_look_judge(sees: bool) -> mock::Reply {
    let first_look = judge(|| ());
    Box::new(move |path, body| {
        let text = body["messages"][1]["content"].as_str().unwrap_or_default();
        let says = |v: Value| {
            let reply = json!({"message": {"content": v.to_string()}, "prompt_eval_count": 500, "eval_count": 30,
                               "done_reason": "stop"});
            (StatusCode::OK, reply)
        };
        match path {
            "/api/show" if sees => {
                (StatusCode::OK, json!({"capabilities": ["completion", "vision"], "model_info": {}}))
            }
            "/api/chat" if text == "Describe each frame." => {
                says(Value::Object((1..=5).map(|i| (format!("frame_{i}"), json!("a test card"))).collect()))
            }
            "/api/chat" if text.contains("\n>> ") => {
                says(json!({"what_happens": "They fall.", "skip": "none", "category": "funny", "score": 5}))
            }
            _ => first_look(path, body),
        }
    })
}

/// `test_video` without sound.
fn silent_video(dir: &Path) -> Option<PathBuf> {
    let path = dir.join("silent.mp4");
    let status = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=150"])
        .args(["-c:v", "mpeg4", "-an"])
        .arg(&path)
        .status();
    match status {
        Ok(s) if s.success() => Some(path),
        _ => {
            eprintln!("skipped: ffmpeg is needed to make the test video");
            None
        }
    }
}

/// A transcript in which nothing is said.
fn empty_transcript_file(dir: &Path) -> PathBuf {
    let path = dir.join("nothing_said.json");
    std::fs::write(&path, Transcript::default().export(TranscriptFormat::Json).unwrap()).unwrap();
    path
}

/// A model that reads pictures and judges by them. The second set of frames it is shown has a bridge fall in its
/// third frame; it picks the line that says so, and agrees on a second look.
fn picture_judge() -> mock::Reply {
    let sets = AtomicUsize::new(0);
    Box::new(move |path, body| {
        let text = body["messages"][1]["content"].as_str().unwrap_or_default();
        let says = |v: Value| {
            let reply = json!({"message": {"content": v.to_string()}, "prompt_eval_count": 500, "eval_count": 30,
                               "done_reason": "stop"});
            (StatusCode::OK, reply)
        };
        match path {
            "/api/show" => (StatusCode::OK, json!({"capabilities": ["completion", "vision"], "model_info": {}})),
            "/api/generate" => (StatusCode::OK, json!({"done": true, "done_reason": "unload"})),
            "/api/chat" if text == "Describe each frame." => {
                let set = sets.fetch_add(1, Ordering::SeqCst);
                let frame =
                    |i: usize| if (set, i) == (1, 3) { "a bridge collapses into the river" } else { "a test card" };
                says(Value::Object((1..=5).map(|i| (format!("frame_{i}"), json!(frame(i)))).collect()))
            }
            "/api/chat" if text.contains("\n>> ") => {
                says(json!({"what_happens": "A bridge falls.", "skip": "none", "category": "funny", "score": 5}))
            }
            "/api/chat" if text.contains("bridge collapses") => says(json!({
                "score": 5, "category": "funny", "title": "Bridge", "setup_time": "", "payoff_time": "[0:01:10]",
                "payoff_line": "(on screen: a bridge collapses into the river)"})),
            "/api/chat" => says(json!({"score": 1, "category": "none", "title": "", "setup_time": "",
                                       "payoff_time": "", "payoff_line": ""})),
            _ => (StatusCode::NOT_FOUND, json!({"error": "no route"})),
        }
    })
}

/// (height, width) in a JPEG's frame header.
fn jpeg_size(jpeg: &[u8]) -> (u16, u16) {
    let be = |i: usize| u16::from_be_bytes([jpeg[i], jpeg[i + 1]]);
    let mut i = 2;
    loop {
        if (0xC0..=0xC2).contains(&jpeg[i + 1]) {
            return (be(i + 5), be(i + 7));
        }
        i += 2 + be(i + 2) as usize;
    }
}

#[test]
fn a_frame_is_a_jpeg_no_taller_than_asked_for() {
    let dir = testutil::scratch_dir("pipeline_frame");
    let Some(vod) = test_video(&dir) else { return };
    let tools = crate::media::MediaTools::default();
    let small = tools.frame(&vod, 70.0, 120).unwrap();
    assert_eq!((&small[..3], jpeg_size(&small)), (&[0xFF, 0xD8, 0xFF][..], (120, 160)));
    // The video is 240 high: a frame isn't made bigger than it is.
    assert_eq!(jpeg_size(&tools.frame(&vod, 70.0, 448).unwrap()), (240, 320));
    // Past the end there is no frame.
    let err = tools.frame(&vod, 900.0, 448).unwrap_err().to_string();
    assert!(err.contains("ffmpeg"), "{err}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_second_look_that_reads_the_screen_is_shown_the_vods_frames() {
    let dir = testutil::scratch_dir("pipeline_screen");
    let Some(vod) = test_video(&dir) else { return };
    let (provider, log) = provider(two_look_judge(true)).await;
    let mut request = RunRequest { transcript: Some(transcript_file(&dir)), ..job(vod) };
    request.profile.check = crate::select::CheckOptions { on: true, screen: true };
    request.profile.vision = Some("ollama/eyes:8b".parse().unwrap());
    let (summary, moments) = run(&request, provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
    // The bridge line, picked by two windows: its frames described once, and both looks agree.
    let report = &summary.selection;
    assert_eq!((report.checked, report.check_doubted, report.described, moments.len()), (2, 0, 1, 1));
    assert!(moments[0].highlight && moments[0].doubt.is_none());
    // The model for the pictures is shown five frames of the VOD.
    let bodies = log.bodies("/api/chat");
    let shown: Vec<&Value> = bodies.iter().filter(|b| b["messages"][1]["content"] == "Describe each frame.").collect();
    assert_eq!((shown.len(), &shown[0]["model"]), (1, &json!("eyes:8b")));
    let pictures = shown[0]["messages"][1]["images"].as_array().unwrap();
    assert_eq!(pictures.len(), 5);
    assert!(pictures.iter().all(|p| p.as_str().unwrap().starts_with("/9j/")), "JPEGs, as base64");
    // The language model's second look reads what they showed.
    let look = bodies.iter().find(|b| b["messages"][1]["content"].as_str().unwrap().contains("\n>> ")).unwrap();
    assert_eq!(look["model"], "judge:9b");
    let text = look["messages"][1]["content"].as_str().unwrap();
    assert!(text.contains(">> [0:01:10] we fell off the bridge again\n[0:01:10] (on screen: a test card)\n"), "{text}");
    // Both models are let go, and the run's log says what was seen.
    let let_go: Vec<Value> = log.bodies("/api/generate").iter().map(|b| b["model"].clone()).collect();
    assert_eq!(let_go, ["judge:9b", "eyes:8b"]);
    let said = load_results(&summary.job_file.unwrap()).unwrap().log_text();
    assert!(said.contains("Second looks read the screen: ollama/eyes:8b describes frames around each pick"), "{said}");
    assert!(said.contains("on screen 1 of 1 [0:01:10]: a test card; "), "{said}");
    assert!(said.contains("0 candidates set aside for review; 1 line read with what was on screen"), "{said}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_vision_model_that_cannot_read_pictures_costs_a_run_its_eyes_not_its_results() {
    let dir = testutil::scratch_dir("pipeline_blind");
    let Some(vod) = test_video(&dir) else { return };
    let (provider, log) = provider(two_look_judge(false)).await;
    let mut request = RunRequest { transcript: Some(transcript_file(&dir)), ..job(vod) };
    request.profile.check = crate::select::CheckOptions { on: true, screen: true };
    request.profile.vision = Some("ollama/blind:9b".parse().unwrap());
    let (summary, moments) = run(&request, provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
    // The run is whole but for its eyes: the second looks were had on the transcript alone.
    assert_eq!((moments.len(), summary.selection.checked, summary.selection.described), (1, 2, 0));
    assert!(log.bodies("/api/chat").iter().all(|b| b["messages"][1].get("images").is_none()));
    // And it says so: in its summary, the log as it happened, the list, and the job file.
    let lost = &summary.lost;
    assert_eq!(lost.len(), 1, "{lost:?}");
    assert!(lost[0].whole && lost[0].sense == Sense::See && lost[0].reason.contains("blind:9b can't read pictures"));
    let list = std::fs::read_to_string(summary.output_dir.join("Analysis/moments.md")).unwrap();
    assert!(list.contains("\n> Vision lost: "), "{list}");
    let saved = load_results(&summary.job_file.unwrap()).unwrap();
    assert_eq!(&saved.summary.as_ref().unwrap().lost, lost);
    let said = saved.log_text();
    assert!(said.contains("Vision lost: ") && said.contains("blind:9b can't read pictures"), "{said}");
    assert!(said.contains("Finished: 1 moment") && said.contains("; vision lost"), "{said}");
    // Said before the first window was judged, not after.
    assert!(said.find("Vision lost: ").unwrap() < said.find("window 1 of 3").unwrap());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_video_in_which_nothing_is_heard_is_judged_by_its_picture() {
    let dir = testutil::scratch_dir("pipeline_silent");
    let Some(vod) = silent_video(&dir) else { return };
    let (provider, log) = provider(picture_judge()).await;
    let mut request = RunRequest { transcript: Some(empty_transcript_file(&dir)), ..job(vod) };
    request.profile.check = crate::select::CheckOptions { on: true, screen: true };
    let (summary, moments) = run(&request, provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
    // Hearing is lost, whole, and the run says so.
    let lost = &summary.lost;
    assert_eq!(lost.len(), 1, "{lost:?}");
    assert_eq!(
        (lost[0].sense, lost[0].whole, lost[0].reason.as_str()),
        (Sense::Hear, true, "the transcript has no lines")
    );
    // The picture stood in: the whole video was watched, a frame every 10 s, five to a request, before any
    // window was judged; then the frames around the pick, for its second look.
    let bodies = log.bodies("/api/chat");
    let shown: Vec<usize> =
        (0..bodies.len()).filter(|&i| bodies[i]["messages"][1]["content"] == "Describe each frame.").collect();
    assert_eq!(shown, [0, 1, 2, bodies.len() - 2]);
    assert!(shown.iter().all(|&i| bodies[i]["messages"][1]["images"].as_array().unwrap().len() == 5));
    // What the describer wrote is what the judge read, told that its lines are the picture's.
    let judged = &bodies[3];
    assert!(judged["messages"][0]["content"].as_str().unwrap().contains("Every line says what the picture showed"));
    let read = judged["messages"][1]["content"].as_str().unwrap();
    assert!(
        read.contains("[0:01:00] (on screen: a test card)\n[0:01:10] (on screen: a bridge collapses into the river)\n"),
        "{read}"
    );
    // The moment is grounded as a spoken one is: the line is one the judge was shown, its time is the frame's.
    assert_eq!((moments.len(), summary.selection.windows, summary.selection.grounded), (1, 3, 2));
    let m = &moments[0];
    assert!(m.highlight && m.quote.contains("a bridge collapses into the river"), "{m:?}");
    let span = m.quote_span.unwrap();
    assert!(span.start >= 70.0 && span.end <= 80.0, "{span:?}");
    assert!(m.pieces[0].start <= 70.0 && m.pieces[0].end >= 79.0);
    // No transcript file is written of a video nothing was heard in; the list says what the run went without.
    assert_eq!((summary.transcript.words, summary.selection.watched), (0, 15));
    let rel: Vec<String> = summary
        .outputs
        .iter()
        .map(|p| p.strip_prefix(&summary.output_dir).unwrap().to_string_lossy().replace('\\', "/"))
        .collect();
    assert_eq!(rel, ["Analysis/moments.md", "Edit/silent_selects.xml", "Edit/silent_montage.xml"]);
    let list = std::fs::read_to_string(&summary.outputs[0]).unwrap();
    let notice = format!("\n> Hearing lost: the transcript has no lines. {}", Sense::Hear.effect(true));
    assert!(list.contains(&notice), "{list}");
    let said = load_results(&summary.job_file.unwrap()).unwrap().log_text();
    assert!(said.contains("Nothing was heard: judge:9b watches the picture, a frame every 10 s"), "{said}");
    assert!(said.contains("No transcript file: nothing was heard") && said.contains("; hearing lost"), "{said}");
}

#[tokio::test(flavor = "multi_thread")]
async fn with_nothing_heard_and_nothing_seen_there_is_nothing_to_judge() {
    let dir = testutil::scratch_dir("pipeline_senseless");
    let Some(vod) = silent_video(&dir) else { return };
    // No vision model is set: the run stops, saying both ways out, before the deciding model is asked anything.
    let (no_eyes, log) = provider(picture_judge()).await;
    let request = RunRequest { transcript: Some(empty_transcript_file(&dir)), ..job(vod.clone()) };
    let err = run(&request, no_eyes.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap_err().to_string();
    assert!(
        err.starts_with("Nothing to judge. Hearing lost: the transcript has no lines. No vision model is set"),
        "{err}"
    );
    assert!(log.bodies("/api/chat").is_empty());
    // A vision model that can't read pictures: both senses are lost, and both are named.
    let (blind, _) = provider(two_look_judge(false)).await;
    let mut request = request;
    request.profile.check = crate::select::CheckOptions { on: true, screen: true };
    let err = run(&request, blind.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap_err().to_string();
    assert!(err.contains("Hearing lost: the transcript has no lines. Vision lost: "), "{err}");
    assert!(err.ends_with("Set one of them right and run again."), "{err}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_video_without_sound_but_with_a_transcript_loses_only_its_loudness() {
    let dir = testutil::scratch_dir("pipeline_mute");
    let Some(vod) = silent_video(&dir) else { return };
    let (provider, _) = provider(judge(|| ())).await;
    let request = RunRequest { transcript: Some(transcript_file(&dir)), ..job(vod) };
    let (summary, moments) = run(&request, provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
    assert_eq!(moments.len(), 1);
    let lost = &summary.lost;
    assert_eq!((lost.len(), lost[0].sense, lost[0].whole), (1, Sense::Hear, false), "{lost:?}");
    assert_eq!(lost[0].reason, "the sound's loudness wasn't measured (this file has no sound)");
    let said = load_results(&summary.job_file.unwrap()).unwrap().log_text();
    assert!(said.contains("Hearing lost in part: the sound's loudness wasn't measured"), "{said}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_speech_model_that_fails_leaves_the_picture_to_judge() {
    let dir = testutil::scratch_dir("pipeline_deaf");
    let Some(vod) = test_video(&dir) else { return };
    // A speech model's file that is no model: of the size expected, so nothing is downloaded, with nothing in it.
    let models = dir.join("models");
    std::fs::create_dir_all(&models).unwrap();
    let speech = crate::models::WHISPER_MODELS.iter().min_by_key(|m| m.size).unwrap();
    for file in [speech, &crate::models::VAD_MODEL] {
        std::fs::File::create(models.join(file.file)).unwrap().set_len(file.size).unwrap();
    }
    let (provider, _) = provider(picture_judge()).await;
    let mut request = RunRequest { models_dir: Some(models), ..job(vod) };
    request.profile.speech.model = speech.id.into();
    request.profile.check = crate::select::CheckOptions { on: true, screen: true };
    let (summary, moments) = run(&request, provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
    // Nothing was heard, the run says why, and the picture stood in.
    let lost = &summary.lost;
    assert_eq!((lost.len(), lost[0].sense, lost[0].whole), (1, Sense::Hear, true), "{lost:?}");
    assert_eq!((moments.len(), summary.transcript.words, summary.selection.watched), (1, 0, 15));
    assert!(moments[0].quote.contains("a bridge collapses into the river"));
    // The sound itself was there: its loudness is measured, and cuts can still be moved to quiet spots.
    assert!(summary.work_dir.join(Project::ENVELOPE).is_file());
    let said = load_results(&summary.job_file.unwrap()).unwrap().log_text();
    assert!(said.contains("Hearing lost: ") && said.contains("; hearing lost"), "{said}");
}

#[tokio::test(flavor = "multi_thread")]
async fn the_sense_a_profile_has_lead_is_the_one_the_first_pass_reads() {
    let dir = testutil::scratch_dir("pipeline_lead");
    let Some(vod) = test_video(&dir) else { return };
    let user = |b: &Value| b["messages"][1]["content"].as_str().unwrap_or_default().to_string();
    let describes = |b: &Value| user(b) == "Describe each frame.";
    let spoken = "[0:01:10] we fell off the bridge again\n";
    let pictured = "[0:01:10] (on screen: a bridge collapses into the river)\n";

    // What was shown leads: the whole video is watched first (150 s: three sets of five frames), every window
    // holds the picture's lines alone, and the moment is the one the picture shows. The transcript is still
    // there, and still written out.
    let (model, log) = provider(picture_judge()).await;
    let shared = RunOptions { work_dir: Some(dir.join("work")), ..RunOptions::default() };
    let mut request =
        RunRequest { transcript: Some(transcript_file(&dir)), job_name: Some("shown".into()), ..job(vod.clone()) };
    request.profile.lead = Lead::Shown;
    let (summary, moments) = run(&request, model.as_ref(), &shared, Arc::new(|_| {})).await.unwrap();
    let bodies = log.bodies("/api/chat");
    assert_eq!(bodies.iter().take_while(|b| describes(b)).count(), 3);
    let windows: Vec<String> = bodies.iter().filter(|b| !describes(b)).map(user).collect();
    assert_eq!(windows.len(), 3);
    assert!(windows.iter().all(|w| !w.contains("routine line") && w.contains("(on screen: a test card)")));
    assert!(moments.len() == 1 && moments[0].quote.contains("a bridge collapses"), "{moments:?}");
    assert_eq!((summary.selection.watched, summary.lost.len()), (15, 0));
    assert!(summary.transcript.words > 0 && summary.outputs.iter().any(|p| p.ends_with("transcript.srt")));
    let said = load_results(&summary.job_file.unwrap()).unwrap().log_text();
    assert!(said.contains("judge:9b watches the picture, a frame every 10 s") && !said.contains("Nothing was heard"));
    assert!(said.contains("first pass read what was shown: 15 lines of what was shown"), "{said}");

    // Both lead: the windows hold the two timelines as one. The watch is not made again.
    let mut request = RunRequest { job_name: Some("both".into()), ..request };
    request.profile.lead = Lead::Both;
    let asked_before = log.bodies("/api/chat").len();
    let (summary, moments) = run(&request, model.as_ref(), &shared, Arc::new(|_| {})).await.unwrap();
    let bodies = log.bodies("/api/chat")[asked_before..].to_vec();
    assert!(bodies.iter().all(|b| !describes(b)), "the watch is in Work/ already");
    assert!(bodies.iter().any(|b| user(b).contains(&format!("{spoken}{pictured}"))), "{}", user(&bodies[1]));
    assert_eq!((moments.len(), summary.selection.watched), (1, 15));

    // What was shown is to lead and the model can't read pictures: the lead passes to what was said, the run
    // says so, and its moment is the transcript's.
    let (blind, _) = provider(two_look_judge(false)).await;
    let mut request = RunRequest { job_name: Some("handed over".into()), ..request };
    request.profile.lead = Lead::Shown;
    let (summary, moments) = run(&request, blind.as_ref(), &shared, Arc::new(|_| {})).await.unwrap();
    assert_eq!((moments.len(), moments[0].quote.as_str()), (1, "we fell off the bridge again"));
    assert_eq!((summary.lost.len(), summary.lost[0].sense, summary.selection.watched), (1, Sense::See, 0));
    let said = load_results(&summary.job_file.unwrap()).unwrap().log_text();
    assert!(said.contains("First pass reads what was said, not what was shown: the other sense was lost"), "{said}");
}

/// A server that speaks OpenAI's API, which can't say whether its model reads pictures: the model calls the two
/// test pictures `named`, describes the frames it is shown and judges by what it reads, as `picture_judge` does.
async fn unsaid_sight(named: (&'static str, &'static str)) -> (Box<dyn LlmProvider>, mock::Recorded) {
    let sets = AtomicUsize::new(0);
    let reply: mock::Reply = Box::new(move |_, body| {
        let content = &body["messages"][1]["content"];
        let text = content.as_str().or_else(|| content.as_array()?.last()?["text"].as_str()).unwrap_or_default();
        let verdict = |score: u8, category: &str, line: &str| {
            json!({"score": score, "category": category, "title": "Bridge", "setup_time": "", "payoff_time": "[0:01:10]",
                   "payoff_line": line})
        };
        let says = if text.starts_with("Two pictures are shown") {
            json!({"first": named.0, "second": named.1})
        } else if text == "Describe each frame." {
            let set = sets.fetch_add(1, Ordering::SeqCst);
            let frame = |i: usize| if (set, i) == (1, 3) { "a bridge collapses into the river" } else { "a test card" };
            Value::Object((1..=5).map(|i| (format!("frame_{i}"), json!(frame(i)))).collect())
        } else if text.contains("bridge collapses") {
            verdict(5, "funny", "(on screen: a bridge collapses into the river)")
        } else if text.contains("bridge") {
            verdict(5, "funny", "we fell off the bridge again")
        } else {
            verdict(1, "none", "")
        };
        let reply = json!({"choices": [{"message": {"content": says.to_string()}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 500, "completion_tokens": 30}});
        (StatusCode::OK, reply)
    });
    let (base_url, log) = mock::serve(reply).await;
    let kind = ProviderKind::OpenAiCompatible;
    let config = ProviderConfig { name: "a server".into(), kind, base_url, keychain_entry: None };
    (config.connect(None).unwrap(), log)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_whose_server_cant_say_proves_its_sight_once_before_its_first_frame() {
    let dir = testutil::scratch_dir("pipeline_unsaid_sight");
    let Some(vod) = test_video(&dir) else { return };
    // Pictures in each request the server got.
    let pictures = |log: &mock::Recorded| -> Vec<usize> {
        let sent = |b: &Value| b["messages"][1]["content"].as_array().map_or(0, |parts| parts.len() - 1);
        log.bodies("/chat/completions").iter().map(sent).collect()
    };
    let mut request = RunRequest { transcript: Some(transcript_file(&dir)), job_name: Some("seen".into()), ..job(vod) };
    request.profile.model = "lmstudio/eyes-and-words".parse().unwrap();
    request.profile.lead = Lead::Shown;

    // The model names the two test pictures: asked once. Then the watch, five frames a request, each a JPEG in a
    // data URL; then the windows, which read the picture's lines.
    let (model, log) = unsaid_sight(("yellow", "green")).await;
    let (summary, moments) = run(&request, model.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
    assert_eq!(pictures(&log), [2, 5, 5, 5, 0, 0, 0]);
    let frame = log.bodies("/chat/completions")[1]["messages"][1]["content"][0]["image_url"]["url"].clone();
    assert!(frame.as_str().unwrap().starts_with("data:image/jpeg;base64,/9j/"));
    assert!(moments.len() == 1 && moments[0].quote.contains("a bridge collapses"), "{moments:?}");
    // The pictures' tokens are counted with the windows'.
    assert_eq!((summary.lost.len(), summary.selection.watched, summary.selection.input_tokens), (0, 15, 6 * 500));

    // The model names them wrong (it reads no pictures, or its server drops them): seeing is lost before a frame is
    // sent, in the test's words, and what was said leads.
    let (model, log) = unsaid_sight(("red", "blue")).await;
    let request = RunRequest { job_name: Some("unseen".into()), ..request };
    let (summary, moments) = run(&request, model.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
    assert_eq!(pictures(&log), [2, 0, 0, 0]);
    assert_eq!((moments.len(), moments[0].quote.as_str()), (1, "we fell off the bridge again"));
    let lost = &summary.lost;
    assert!(lost.len() == 1 && lost[0].sense == Sense::See && lost[0].whole, "{lost:?}");
    assert!(lost[0].reason.contains("called them red and blue"), "{lost:?}");
}

#[test]
fn a_profile_says_what_its_run_asks_for() {
    let mut profile = Profile::default();
    // Four hours: a window a minute, and nothing watched while what was said leads.
    let asks = profile.asks(4.0 * 3600.0);
    assert_eq!((asks.windows, asks.watch), (240, 0));
    profile.lead = Lead::Both;
    assert_eq!(profile.asks(4.0 * 3600.0).watch, 288);
    profile.seeing.every_s = 20.0;
    assert_eq!(profile.asks(4.0 * 3600.0).watch, 144);
    // A watch needs a model for the pictures whether or not a second look does.
    assert_eq!(profile.vision_model(), Some(&profile.model));
    profile.lead = Lead::Said;
    assert_eq!(profile.vision_model(), None);
}

#[test]
fn a_vision_model_runs_where_it_is_set_up() {
    let dir = testutil::scratch_dir("vision_elsewhere");
    let vod = dir.join("v.mp4");
    std::fs::write(&vod, b"x").unwrap();
    let mut r = job(vod);
    let problem = |r: &RunRequest| r.problems().iter().any(|p| p.contains("vision model"));
    r.profile.check = crate::select::CheckOptions { on: true, screen: true };
    // In the language model's runtime: one connection for both.
    r.profile.vision = Some("ollama/eyes:8b".parse().unwrap());
    assert!(!problem(&r) && r.vision_provider().unwrap().is_none(), "{:?}", r.problems());
    // An API's, or another Ollama's: its own.
    r.profile.vision = Some("anthropic/some-model".parse().unwrap());
    let api = r.vision_provider().unwrap().unwrap();
    assert!(!problem(&r) && api.base_url == "https://api.anthropic.com", "{:?}", r.problems());
    (r.profile.vision, r.profile.vision_base_url) =
        (Some("ollama/eyes:8b".parse().unwrap()), Some("http://10.0.0.5:11434".into()));
    assert_eq!(r.vision_provider().unwrap().unwrap().base_url, "http://10.0.0.5:11434");
    // Another server needs its address.
    (r.profile.vision, r.profile.vision_base_url) = (Some("custom/eyes".parse().unwrap()), None);
    assert!(problem(&r), "{:?}", r.problems());
    // A vision model left blank is the language model.
    r.profile.vision = Some(ModelRef { provider: "anthropic".into(), model: " ".into() });
    assert!(!problem(&r) && r.profile.tidy().vision_model() == Some(&r.profile.model));
}

#[tokio::test(flavor = "multi_thread")]
async fn pictures_go_to_the_vision_models_own_runtime() {
    let dir = testutil::scratch_dir("pipeline_eyes_elsewhere");
    let Some(vod) = test_video(&dir) else { return };
    // Two runtimes that could each do it all: the language model's, and the vision model's.
    let (language, at_home) = provider(picture_judge()).await;
    let (eyes_base, at_eyes) = mock::serve(picture_judge()).await;
    let mut request = RunRequest { transcript: Some(transcript_file(&dir)), ..job(vod) };
    (request.profile.lead, request.profile.vision) = (Lead::Shown, Some("ollama/eyes:8b".parse().unwrap()));
    request.profile.vision_base_url = Some(eyes_base);
    let (summary, moments) = run(&request, language.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
    let describes = |b: &Value| b["messages"][1]["content"] == "Describe each frame.";
    let (home, eyes) = (at_home.bodies("/api/chat"), at_eyes.bodies("/api/chat"));
    // The watch went to the vision model's runtime, every window to the language model's.
    assert!(eyes.len() == 3 && eyes.iter().all(describes), "{} requests", eyes.len());
    assert!(home.len() == 3 && !home.iter().any(describes), "{} requests", home.len());
    assert!(moments.len() == 1 && moments[0].quote.contains("a bridge collapses"), "{moments:?}");
    assert!(summary.lost.is_empty(), "{:?}", summary.lost);
    let said = load_results(&summary.job_file.unwrap()).unwrap().log_text();
    assert!(said.contains("Pictures go to ollama/eyes:8b at http://"), "{said}");
    // A vision model's runtime that isn't there is seeing lost, and what was said leads.
    let gone = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    request.profile.vision_base_url = Some(format!("http://127.0.0.1:{gone}"));
    request.job_name = Some("eyes gone".into());
    let (summary, _) = run(&request, language.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
    let lost = &summary.lost;
    assert!(lost.len() == 1 && lost[0].sense == Sense::See && lost[0].whole, "{lost:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn preparing_into_a_work_folder_writes_nothing_beside_the_vod() {
    let dir = testutil::scratch_dir("prepare_elsewhere");
    let Some(vod) = test_video(&dir) else { return };
    let opts = RunOptions { work_dir: Some(dir.join("work")), ..RunOptions::default() };
    let mut request = RunRequest { transcript: Some(transcript_file(&dir)), ..job(vod.clone()) };
    // All of the VOD, and a part of it (its folders carry the segment).
    for segment in [None, Some(Span { start: 0.0, end: 30.0 })] {
        request.segment = segment;
        let quiet: Events = Arc::new(|_| {});
        prepare(&request, &opts, &quiet).await.unwrap();
        let project = Project::plan(&vod, None, None, opts.work_dir.as_deref(), segment);
        assert!(!project.root.exists() && project.path(Project::TRANSCRIPT).exists(), "{:?}", project.root);
    }
}

fn transcript_file(dir: &Path) -> PathBuf {
    let path = dir.join("transcript_in.json");
    std::fs::write(&path, transcript().export(TranscriptFormat::Json).unwrap()).unwrap();
    path
}

#[test]
fn output_folders() {
    let abs = |p: &str| std::path::absolute(p).unwrap();
    let p = Project::plan(Path::new("videos/My Stream.mp4"), None, None, None, None);
    assert_eq!((p.root.clone(), p.work.clone()), (abs("videos/My Stream"), abs("videos/My Stream/Work")));
    assert_eq!(
        (p.edit(), p.analysis(), p.clips()),
        (p.root.join("Edit"), p.root.join("Analysis"), p.root.join("Clips"))
    );
    assert_eq!(p.stem(), "My Stream");
    let p = Project::plan(Path::new("a.mkv"), None, Some(Path::new("out")), Some(Path::new("cache/a")), None);
    assert_eq!((p.root, p.work), (PathBuf::from("out/a"), PathBuf::from("cache/a")));
}

#[test]
fn run_requests_fill_in_defaults() {
    // A request as job files kept it before profiles: criteria with an id and a name, no profile name.
    let mut criteria = serde_json::to_value(Profile::default().criteria).unwrap();
    criteria["id"] = json!("default");
    criteria["name"] = json!("Highlights");
    let req: RunRequest = serde_json::from_value(json!({
        "vod": "v.mp4",
        "criteria": criteria,
        "model": {"provider": "ollama", "model": "m"},
        "base_url": null,
        "outputs": [{"tier": "selects", "format": "fcp7_xml", "gap_s": 1.0}],
        "rank": {"min_score": 4},
    }))
    .unwrap();
    let p = &req.profile;
    assert_eq!((p.temperature, p.speech.clone(), p.name.as_str()), (0.2, TranscribeOptions::default(), ""));
    assert_eq!((p.rank.min_score, p.rank.dedupe_s, p.outputs.len()), (4, 25.0, 1));
    assert_eq!((&p.criteria, &req.output_base, req.segment), (&Profile::default().criteria, &None, None));
    assert_eq!(req.provider().unwrap().kind, ProviderKind::Ollama);
    // Written back, the profile's fields are still next to the VOD's.
    let back = serde_json::to_value(&req).unwrap();
    assert_eq!((back["model"]["model"].as_str(), back.get("profile")), (Some("m"), None));
}

#[tokio::test]
async fn problems_are_listed_together() {
    let dir = testutil::scratch_dir("pipeline_problems");
    let mut r = job(dir.join("missing.mp4"));
    r.transcript = Some(PathBuf::new());
    r.profile.model.model = String::new();
    r.profile.criteria.categories.iter_mut().for_each(|c| c.highlight = false);
    r.profile.criteria.max_length_s = 1.0;
    r.profile.temperature = f64::NAN;
    let problems = r.problems();
    for words in
        ["VOD not found", "Choose a transcript file", "Pick a model", "highlight", "Shortest moment", "Temperature"]
    {
        assert!(problems.iter().any(|p| p.contains(words)), "{words}: {problems:?}");
    }
    assert_eq!(problems.len(), 6, "{problems:?}");
    // A server that isn't built in needs its address; a blank one is none.
    let mut r = job(dir.join("missing.mp4"));
    (r.profile.model.provider, r.profile.base_url) = ("custom".into(), Some(" ".into()));
    assert!(r.problems().iter().any(|p| p == "Enter server address."));
    // The run refuses it before making any folder.
    let provider = ProviderConfig::builtin("ollama").unwrap().connect(None).unwrap();
    let err = run(&r, provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap_err();
    assert!(err.to_string().contains("Enter server address."), "{err}");
    assert!(!dir.join("missing").exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_vod_runs_end_to_end_and_resumes() {
    let dir = testutil::scratch_dir("pipeline");
    let Some(vod) = test_video(&dir) else { return };
    let (provider, log) = provider(judge(|| ())).await;
    let request = RunRequest { transcript: Some(transcript_file(&dir)), ..job(vod.clone()) };
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let record = seen.clone();
    let events: Events = Arc::new(move |e| record.lock().unwrap().push(serde_json::to_value(&e).unwrap()));
    let (summary, moments) = run(&request, provider.as_ref(), &RunOptions::default(), events).await.unwrap();

    // The output folder is named after the VOD, next to it; the stages' artifacts are in its Work folder.
    assert_eq!(summary.output_dir, std::path::absolute(dir.join("clip")).unwrap());
    assert_eq!(summary.work_dir, summary.output_dir.join("Work"));
    for name in [Project::PROBE, Project::TRANSCRIPT, Project::AUDIO, Project::ENVELOPE, Project::MOMENTS] {
        assert!(summary.work_dir.join(name).is_file(), "{name}");
    }
    let env = Envelope::load(&summary.work_dir.join(Project::ENVELOPE)).unwrap();
    assert!((env.db.len() as i64 - 15_000).abs() <= 5, "{}", env.db.len());

    // Windows at 0, 60 and 120 s; one moment (picked by two windows), cut on the 30 fps grid around its words.
    assert_eq!((summary.selection.windows, summary.moments), (3, 1));
    let cut = moments[0].pieces[0];
    assert!(cut.start <= 70.0 && cut.end >= 72.9 && cut.len() <= 25.5, "{cut:?}");
    assert!(((cut.start * 30.0) - (cut.start * 30.0).round()).abs() < 1e-6);

    // Timelines in Edit, lists and the transcript in Analysis.
    let rel: Vec<String> = summary
        .outputs
        .iter()
        .map(|p| p.strip_prefix(&summary.output_dir).unwrap().to_string_lossy().replace('\\', "/"))
        .collect();
    assert_eq!(
        rel,
        ["Analysis/transcript.srt", "Analysis/moments.md", "Edit/clip_selects.xml", "Edit/clip_montage.xml"]
    );
    for p in &summary.outputs {
        assert!(p.is_file(), "{}", p.display());
    }
    let xml = std::fs::read_to_string(&summary.outputs[3]).unwrap();
    assert!(xml.contains("<name>clip montage</name>") && xml.contains("<timebase>30</timebase>"));
    assert_eq!(summary.montage.as_ref().map(|m| m.moments), Some(1));
    assert!(!summary.output_dir.join("Clips").exists(), "Clips is made only when clips are asked for");

    // The job file reads back (given as the file or its folder), with the settings and stage times.
    let saved = load_results(&summary.output_dir).unwrap();
    let (report, listed) = (saved.summary.clone().unwrap(), saved.moments.clone());
    let name = report.request.as_ref().map(|r| r.profile.name.clone());
    assert_eq!((report.moments, listed.len(), name), (1, 1, Some(Profile::default().name)));
    assert!(report.stages.iter().any(|s| s.stage == Stage::Select) && report.transcript.words > 0);

    let events: Vec<Value> = seen.lock().unwrap().clone();
    assert!(
        events.iter().any(|e| e["event"] == "progress" && e["stage"] == "extract_audio" && e["detail"].is_string())
    );
    assert!(events.iter().any(|e| e["event"] == "progress" && e["detail"] == "window 3 of 3"));
    let records: Vec<Value> = events.iter().filter(|e| e["event"] == "record").cloned().collect();
    assert!(records.iter().any(|e| e["kind"] == "note"));
    let details = |stage: &str| -> Vec<String> {
        let of_stage = records.iter().filter(|e| e["kind"] == "detail" && e["stage"] == stage);
        of_stage.map(|e| e["message"].as_str().unwrap().to_string()).collect()
    };
    assert!(details("select").iter().any(|m| m.starts_with("window 2 of 3 (0:01:00-0:03:00): 5 funny \"Bridge\"")));
    assert_eq!(details("export").len(), 4);

    // The job file has the records as they were sent: the settings, every stage, each window, and the model
    // was let go after selection; Work/run.log has them as text.
    let job_file = summary.output_dir.join("clip.vodstudio");
    assert_eq!(summary.job_file.as_deref(), Some(job_file.as_path()));
    assert_eq!(load_results(&job_file).unwrap().records, saved.records);
    let sent: Vec<Value> = records
        .iter()
        .map(|e| {
            let mut e = e.clone();
            e.as_object_mut().unwrap().remove("event");
            e
        })
        .collect();
    assert_eq!(serde_json::to_value(&saved.records).unwrap(), Value::Array(sent));
    let text = saved.log_text();
    assert!(std::fs::read_to_string(summary.work_dir.join(Project::RUN_LOG)).unwrap().contains(&text));
    for needle in [
        "VODStudio",
        "run ===",
        "\"criteria\"",
        "[probe] done in",
        "[select] window 3 of 3",
        "[select] unloaded ollama/judge:9b",
    ] {
        assert!(text.contains(needle), "{needle} in\n{text}");
    }
    assert_eq!(log.bodies("/api/generate"), [json!({"model": "judge:9b", "keep_alive": 0})]);
    let request = summary.request.as_ref().unwrap();
    assert_eq!((request.vod.as_path(), request.profile.model.model.as_str()), (summary.vod.as_path(), "judge:9b"));
    let last = events.last().unwrap();
    assert_eq!((&last["event"], &last["kind"], last.get("stage")), (&json!("record"), &json!("done"), None));

    // Again: audio, signals and verdicts come from the Work folder.
    let calls = log.bodies("/api/chat").len();
    let wav_time = std::fs::metadata(summary.work_dir.join(Project::AUDIO)).unwrap().modified().unwrap();
    let (again, _) = run(&job(vod), provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
    assert_eq!(log.bodies("/api/chat").len(), calls);
    assert_eq!(log.bodies("/api/generate").len(), 1, "nothing judged, nothing to unload");
    assert_eq!(std::fs::metadata(again.work_dir.join(Project::AUDIO)).unwrap().modified().unwrap(), wav_time);
    assert_eq!(again.moments, 1);
}

#[test]
fn a_segment_gets_its_own_folder() {
    let seg = Span { start: 3600.0, end: 5430.5 };
    assert_eq!(segment_label(seg), "1h00m00s-1h30m30s");
    let p = Project::plan(Path::new("v/My Stream.mp4"), None, None, None, Some(seg));
    assert!(p.root.ends_with("v/My Stream 1h00m00s-1h30m30s") && p.work.ends_with("My Stream 1h00m00s-1h30m30s/Work"));
    assert_eq!(p.job_file().file_name().unwrap(), "My Stream 1h00m00s-1h30m30s.vodstudio");
    let shared = Project::plan(Path::new("a.mkv"), None, None, Some(Path::new("cache")), Some(seg));
    assert!(shared.work.ends_with("cache/segment 1h00m00s-1h30m30s"), "{}", shared.work.display());
}

#[test]
fn an_english_only_speech_model_with_another_language_is_a_problem() {
    let dir = testutil::scratch_dir("english_only");
    let vod = dir.join("v.mp4");
    std::fs::write(&vod, b"x").unwrap();
    let mut r = job(vod);
    r.profile.speech.model = "base.en".into();
    r.profile.speech.language = Some("de".into());
    assert!(r.problems().iter().any(|p| p.contains("English only")), "{:?}", r.problems());
    for language in [Some("en"), None] {
        r.profile.speech.language = language.map(String::from);
        assert!(!r.problems().iter().any(|p| p.contains("English only")), "{language:?}");
    }
}

#[test]
fn a_job_name_names_its_folder() {
    let seg = Span { start: 3600.0, end: 5430.5 };
    let p = Project::plan(Path::new("v/My Stream.mp4"), Some("Best of: May?"), None, None, Some(seg));
    assert!(p.root.ends_with("v/Best of May") && p.work.ends_with("Best of May/Work"), "{}", p.root.display());
    assert_eq!(p.job_file().file_name().unwrap(), "Best of May.vodstudio");
    // Nothing left of it: the VOD's name.
    assert!(Project::plan(Path::new("v/My Stream.mp4"), Some(" ?. "), None, None, None).root.ends_with("v/My Stream"));
    assert_eq!(safe_name("  a \t b. "), Some("a b".into()));
    assert_eq!(safe_name("con"), Some("Job con".into()));
    assert_eq!(safe_name("COM1.txt"), Some("Job COM1.txt".into()));
    assert_eq!(safe_name("COM10"), Some("COM10".into()));
    assert_eq!(safe_name(&"x".repeat(150)).map(|n| n.len()), Some(100));
}

#[test]
fn a_named_job_reuses_the_vods_transcript() {
    let dir = testutil::scratch_dir("pipeline_named_reuse");
    let vod = dir.join("My Stream.mp4");
    let whole = Project::open(&vod, None, None, None, None).unwrap();
    std::fs::write(whole.path(Project::TRANSCRIPT), transcript().export(TranscriptFormat::Json).unwrap()).unwrap();
    let named = Project::plan(&vod, Some("Best of"), None, None, None);
    let found = reusable_transcript(&named, &TranscribeOptions::default(), None, None);
    assert_eq!(found, Some(whole.path(Project::TRANSCRIPT)));
}

#[test]
fn a_transcript_made_without_the_names_is_not_reused() {
    let dir = testutil::scratch_dir("pipeline_names_reuse");
    let vod = dir.join("My Stream.mp4");
    let whole = Project::open(&vod, None, None, None, None).unwrap();
    let model = TranscribeOptions::default().model;
    let made = Provenance { engine: "whisper.cpp".into(), model, language: None, vad: true, vocabulary: vec![] };
    let made = Transcript { provenance: Some(made), ..transcript() };
    std::fs::write(whole.path(Project::TRANSCRIPT), made.export(TranscriptFormat::Json).unwrap()).unwrap();
    let named = Project::plan(&vod, Some("Best of"), None, None, None);
    let names = TranscribeOptions { vocabulary: vec!["Alex".into()], ..TranscribeOptions::default() };
    assert_eq!(reusable_transcript(&named, &names, None, None), None);
    assert!(reusable_transcript(&named, &TranscribeOptions::default(), None, None).is_some());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_named_job_runs_in_its_folder() {
    let dir = testutil::scratch_dir("pipeline_named");
    let Some(vod) = test_video(&dir) else { return };
    let (provider, _) = provider(judge(|| ())).await;
    let name = Some("Best of: May".to_string());
    let request = RunRequest { job_name: name.clone(), transcript: Some(transcript_file(&dir)), ..job(vod) };
    let (summary, _) = run(&request, provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
    assert_eq!(summary.output_dir, std::path::absolute(dir.join("Best of May")).unwrap());
    assert!(summary.output_dir.join("Best of May.vodstudio").is_file());
    assert!(summary.output_dir.join("Edit/Best of May_montage.xml").is_file());
    assert!(!dir.join("clip").exists());
    assert_eq!(summary.request.unwrap().job_name, name);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_segment_runs_on_its_own() {
    let dir = testutil::scratch_dir("pipeline_segment");
    let Some(vod) = test_video(&dir) else { return };
    let (provider, log) = provider(judge(|| ())).await;
    let segment = Span { start: 60.0, end: 150.0 };
    let request = RunRequest { transcript: Some(transcript_file(&dir)), segment: Some(segment), ..job(vod) };
    let (summary, moments) = run(&request, provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();

    // Its own folder and job file, apart from a run of the whole VOD.
    assert_eq!(summary.output_dir, std::path::absolute(dir.join("clip 0h01m00s-0h02m30s")).unwrap());
    assert!(summary.output_dir.join("clip 0h01m00s-0h02m30s.vodstudio").is_file());
    assert!(summary.output_dir.join("Edit/clip 0h01m00s-0h02m30s_montage.xml").is_file());
    assert!(!dir.join("clip").exists());
    // Only the segment was read: its 90 s of audio, windows from its first line (60 and 120 s), in VOD time.
    let env = Envelope::load(&summary.work_dir.join(Project::ENVELOPE)).unwrap();
    assert!((env.db.len() as i64 - 9_000).abs() <= 5, "{}", env.db.len());
    assert_eq!((summary.selection.windows, log.bodies("/api/chat").len()), (2, 2));
    assert_eq!(moments.len(), 1);
    let cut = moments[0].pieces[0];
    assert!(cut.start >= 60.0 && cut.start <= 70.0 && cut.end <= 150.0, "{cut:?}");
    assert_eq!(summary.request.unwrap().segment, Some(segment));
}

#[tokio::test(flavor = "multi_thread")]
async fn only_highlights_go_in_the_montage() {
    let dir = testutil::scratch_dir("pipeline_review");
    let Some(vod) = test_video(&dir) else { return };
    let (provider, _) = provider(judge(|| ())).await;
    let mut request = RunRequest { transcript: Some(transcript_file(&dir)), ..job(vod) };
    request.profile.criteria.categories.iter_mut().find(|c| c.id == "funny").unwrap().highlight = false;
    let (summary, moments) = run(&request, provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
    // Found and listed for review, in the selects, but not in a montage.
    assert_eq!((moments.len(), moments[0].highlight), (1, false));
    assert!(summary.montage.is_none());
    let edit = summary.output_dir.join("Edit");
    assert!(!edit.join("clip_montage.xml").exists() && edit.join("clip_selects.xml").is_file());
    let log = load_results(&summary.job_file.unwrap()).unwrap().log_text();
    assert!(log.contains("No highlight moments, so no montage"), "{log}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cancelled_run_resumes_where_it_stopped() {
    let dir = testutil::scratch_dir("pipeline_cancel");
    let Some(vod) = test_video(&dir) else { return };
    let cancel = CancelToken::new();
    let (stop, calls) = (cancel.clone(), Arc::new(AtomicUsize::new(0)));
    let counter = calls.clone();
    // Stop while the model answers the second window.
    let (provider, log) = provider(judge(move || {
        if counter.fetch_add(1, Ordering::SeqCst) == 1 {
            stop.cancel();
        }
    }))
    .await;
    let request = RunRequest { transcript: Some(transcript_file(&dir)), ..job(vod.clone()) };
    let opts = RunOptions { cancel, ..RunOptions::default() };
    let err = run(&request, provider.as_ref(), &opts, Arc::new(|_| {})).await.unwrap_err();
    assert!(matches!(err, Error::Cancelled), "{err}");
    assert_eq!(log.bodies("/api/chat").len(), 2);

    // The two answered windows were kept: a new run asks only for the third.
    let (summary, _) = run(&job(vod), provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
    assert_eq!((log.bodies("/api/chat").len(), summary.moments), (3, 1));
    // The job file keeps the first run's records, which say where it stopped; the model was let go then too.
    let saved = load_results(&summary.job_file.unwrap()).unwrap();
    let cancelled = LogRecord::new(Some(Stage::Select), RecordKind::Warning, "cancelled");
    assert!(
        saved
            .records
            .iter()
            .any(|r| (r.stage, r.kind, &r.message) == (cancelled.stage, cancelled.kind, &cancelled.message))
    );
    assert_eq!(saved.records.iter().filter(|r| r.is_run_start()).count(), 2);
    assert_eq!(log.bodies("/api/generate").len(), 2);
}

/// A run with Claude: windows judged several at once, and the API key in no file the run writes.
#[tokio::test(flavor = "multi_thread")]
async fn an_api_run_keeps_its_key_out_of_every_file() {
    let dir = testutil::scratch_dir("pipeline_api");
    let Some(vod) = test_video(&dir) else { return };
    let (base, log) = mock::serve(Box::new(|_, body| {
        let text = body["messages"][0]["content"].as_str().unwrap_or_default();
        let verdict = if text.contains("bridge") {
            json!({"score": 5, "category": "funny", "title": "Bridge", "setup_time": "", "payoff_time": "[0:01:10]",
                   "payoff_line": "we fell off the bridge again"})
        } else {
            json!({"score": 1, "category": "none", "title": "", "setup_time": "", "payoff_time": "", "payoff_line": ""})
        };
        let usage = json!({"input_tokens": 20, "output_tokens": 30, "cache_read_input_tokens": 480});
        (
            StatusCode::OK,
            json!({"content": [{"type": "text", "text": verdict.to_string()}], "stop_reason": "end_turn",
                                "usage": usage}),
        )
    }))
    .await;
    let key = "sk-ant-test-0123456789";
    let config = ProviderConfig { base_url: base, ..ProviderConfig::builtin("anthropic").unwrap() };
    let provider = config.connect(Some(key.into())).unwrap();
    let mut request = RunRequest { transcript: Some(transcript_file(&dir)), ..job(vod) };
    request.profile.model = "anthropic/claude-opus-5-5".parse().unwrap();
    let (summary, moments) = run(&request, provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
    assert_eq!((moments.len(), log.bodies("/v1/messages").len()), (1, 3));
    assert!(log.headers("/v1/messages").iter().all(|h| h["x-api-key"] == key));
    // The prompt in all, cache included.
    assert_eq!(summary.selection.input_tokens, 3 * 500);
    let mut files = vec![summary.output_dir.clone()];
    let mut checked = 0;
    while let Some(path) = files.pop() {
        if path.is_dir() {
            files.extend(std::fs::read_dir(&path).unwrap().map(|e| e.unwrap().path()));
        } else {
            let bytes = std::fs::read(&path).unwrap();
            assert!(!bytes.windows(key.len()).any(|w| w == key.as_bytes()), "key in {}", path.display());
            checked += 1;
        }
    }
    assert!(checked >= 8, "{checked} files");
}

/// What a run measures: each stage's time and VODStudio's peak memory, each window's latency and tokens.
#[tokio::test(flavor = "multi_thread")]
async fn runs_measure_their_stages_and_windows() {
    let dir = testutil::scratch_dir("pipeline_measure");
    let Some(vod) = test_video(&dir) else { return };
    let (provider, _) = provider(judge(|| ())).await;
    let request = RunRequest { transcript: Some(transcript_file(&dir)), ..job(vod) };
    let (summary, _) = run(&request, provider.as_ref(), &RunOptions::default(), Arc::new(|_| {})).await.unwrap();
    assert!(summary.stages.iter().all(|s| s.peak_memory_mb.is_some_and(|mb| mb > 0)), "{:?}", summary.stages);
    let saved = load_results(&summary.output_dir).unwrap();
    let windows: Vec<&LogRecord> =
        saved.records.iter().filter(|r| r.data.as_ref().is_some_and(|d| d.get("millis").is_some())).collect();
    assert_eq!(windows.len(), 3);
    let first = windows[0].data.as_ref().unwrap();
    assert!(first["millis"].as_u64().is_some() && first["input_tokens"] == 500, "{first}");
    let done = saved.records.iter().find(|r| r.kind == RecordKind::Done && r.stage == Some(Stage::Select)).unwrap();
    assert!(done.message.contains("memory peaked at") && done.data.as_ref().unwrap()["peak_memory_mb"].is_u64());
}
