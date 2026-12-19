//! Jobs: one VOD through the pipeline. Every stage writes its artifacts to the VOD's project folder, so a
//! job resumes after a crash, a cancel or a closed laptop, and the agent API can run single stages.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::criteria::Criteria;
use crate::llm::{LlmProvider, ModelRef};
use crate::media::{MediaInfo, MediaTools};
use crate::moments::Moment;
use crate::output::{OutputRequest, TextFormat, moments_csv, moments_markdown};
use crate::select::{MediaSignals, RankOptions, Selection, SelectionReport, TrimRules};
use crate::signals::Envelope;
use crate::timeline::{Bumper, BumperSource, Fcp7Xml, Timeline, TimelineExporter, TimelineFormat};
use crate::transcript::{TranscribeOptions, Transcript, TranscriptFormat};
use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Probe,
    /// Fetching speech models on first use.
    Download,
    ExtractAudio,
    Transcribe,
    Signals,
    Select,
    Ground,
    Rank,
    Trim,
    Export,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum SelectionStrategy {
    /// The model judges short overlapping windows; works with small local models and gives tight cuts.
    WindowJudge { window_s: f64, hop_s: f64, picks_per_window: u32 },
    /// The model reads long chunks and returns a shortlist; needs a large context window.
    ChunkReader { chunk_tokens: u32, overlap_s: f64 },
}

impl Default for SelectionStrategy {
    fn default() -> Self {
        Self::WindowJudge { window_s: 120.0, hop_s: 60.0, picks_per_window: 1 }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub vod: PathBuf,
    pub criteria: Criteria,
    pub strategy: SelectionStrategy,
    pub model: ModelRef,
    pub outputs: Vec<OutputRequest>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "event")]
pub enum JobEvent {
    StageStarted { stage: Stage },
    Progress { stage: Stage, fraction: f32 },
    StageFinished { stage: Stage },
    Failed { stage: Stage, message: String },
    Done,
}

/// Where a run reports progress (the CLI prints it, the app shows it, the API streams it).
pub type Events = Arc<dyn Fn(JobEvent) + Send + Sync>;

/// A VOD's project folder: every stage's artifacts.
#[derive(Debug, Clone)]
pub struct Project {
    pub vod: PathBuf,
    pub dir: PathBuf,
}

impl Project {
    pub const PROBE: &'static str = "probe.json";
    pub const TRANSCRIPT: &'static str = "transcript.json";
    pub const AUDIO: &'static str = "audio.wav";
    pub const ENVELOPE: &'static str = "envelope.f32";
    pub const MOMENTS: &'static str = "moments.json";

    /// `<vod folder>/<vod name>.vodstudio/`, or `dir` when given; created if missing.
    pub fn open(vod: &Path, dir: Option<&Path>) -> Result<Self> {
        let dir = match dir {
            Some(d) => d.to_path_buf(),
            None => {
                let stem = vod.file_stem().map_or_else(|| "vod".into(), |s| s.to_string_lossy().into_owned());
                vod.parent().unwrap_or(Path::new(".")).join(format!("{stem}.vodstudio"))
            }
        };
        std::fs::create_dir_all(&dir).map_err(|source| Error::Io { path: dir.clone(), source })?;
        Ok(Self { vod: vod.to_path_buf(), dir })
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    /// The VOD's name without extension, for output file names.
    pub fn stem(&self) -> String {
        self.vod.file_stem().map_or_else(|| "vod".into(), |s| s.to_string_lossy().into_owned())
    }
}

/// Everything about a run that isn't the job itself.
#[derive(Debug, Clone)]
pub struct RunOptions {
    pub out_dir: PathBuf,
    /// Project folder; `None` = next to the VOD.
    pub work_dir: Option<PathBuf>,
    /// A transcript to use instead of transcribing (copied into the project folder).
    pub transcript: Option<PathBuf>,
    /// How to transcribe when there's no transcript yet.
    pub speech: TranscribeOptions,
    pub tools: MediaTools,
    pub rank: RankOptions,
    pub trim: TrimRules,
    pub temperature: f32,
}

impl RunOptions {
    pub fn new(out_dir: PathBuf) -> Self {
        Self {
            out_dir,
            work_dir: None,
            transcript: None,
            speech: TranscribeOptions {
                model: if cfg!(feature = "cuda") { "large-v3-turbo" } else { "small" }.into(),
                language: None,
                vocabulary: vec![],
                use_gpu: true,
            },
            tools: MediaTools::default(),
            rank: RankOptions::default(),
            trim: TrimRules::default(),
            temperature: 0.2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MontageSummary {
    pub moments: usize,
    pub airtime_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSummary {
    pub vod: PathBuf,
    pub project_dir: PathBuf,
    pub media: MediaInfo,
    pub selection: SelectionReport,
    pub moments: usize,
    pub outputs: Vec<PathBuf>,
    pub montage: Option<MontageSummary>,
}

fn write(path: &Path, contents: &[u8]) -> Result<()> {
    std::fs::write(path, contents).map_err(|source| Error::Io { path: path.into(), source })
}

/// Runs blocking work (ffmpeg, file crunching) off the async threads.
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
    tokio::task::spawn_blocking(f).await.map_err(|e| Error::Tool { tool: "worker".into(), message: e.to_string() })?
}

/// What the stages before selection produce: everything a model needs, nothing that needs a model.
#[derive(Debug, Clone)]
pub struct Prepared {
    pub project: Project,
    pub media: MediaInfo,
    pub transcript: Transcript,
    pub envelope: Envelope,
}

/// The stages that need no model: probe, transcript (imported until transcription lands), audio extraction and
/// signals. Artifacts already in the project folder are reused.
pub async fn prepare(vod: &Path, opts: &RunOptions, events: &Events) -> Result<Prepared> {
    let project = Project::open(vod, opts.work_dir.as_deref())?;
    let ev = events.clone();
    let started = move |stage| ev(JobEvent::StageStarted { stage });
    let ev = events.clone();
    let finished = move |stage| ev(JobEvent::StageFinished { stage });

    started(Stage::Probe);
    let (tools, vod) = (opts.tools.clone(), vod.to_path_buf());
    let media = blocking(move || tools.probe(&vod)).await?;
    write(&project.path(Project::PROBE), serde_json::to_string_pretty(&media)?.as_bytes())?;
    finished(Stage::Probe);

    let transcript_path = project.path(Project::TRANSCRIPT);
    let imported = match &opts.transcript {
        Some(src) => {
            let t = Transcript::load(src)?;
            write(&transcript_path, t.export(TranscriptFormat::Json)?.as_bytes())?;
            Some(t)
        }
        None if transcript_path.is_file() => Some(Transcript::load(&transcript_path)?),
        None => None,
    };

    let wav = project.path(Project::AUDIO);
    let envelope_path = project.path(Project::ENVELOPE);
    if (imported.is_none() || !envelope_path.is_file()) && !wav.is_file() {
        started(Stage::ExtractAudio);
        let (tools, info, out, ev) = (opts.tools.clone(), media.clone(), wav.clone(), events.clone());
        blocking(move || {
            tools.extract_audio(&info, &out, None, &|f| {
                ev(JobEvent::Progress { stage: Stage::ExtractAudio, fraction: f })
            })
        })
        .await?;
        finished(Stage::ExtractAudio);
    }

    let transcript = match imported {
        Some(t) => t,
        None => {
            let t = transcribe(&wav, &opts.speech, events).await?;
            write(&transcript_path, t.export(TranscriptFormat::Json)?.as_bytes())?;
            t
        }
    };

    let envelope = if envelope_path.is_file() {
        Envelope::load(&envelope_path)?
    } else {
        started(Stage::Signals);
        let env = blocking(move || {
            let env = Envelope::from_wav(&wav)?;
            env.save(&envelope_path)?;
            Ok(env)
        })
        .await?;
        finished(Stage::Signals);
        env
    };
    Ok(Prepared { project, media, transcript, envelope })
}

/// Recognizes `wav` with whisper.cpp, fetching the speech model on first use.
#[cfg(feature = "whisper")]
async fn transcribe(wav: &Path, speech: &TranscribeOptions, events: &Events) -> Result<Transcript> {
    use crate::models;
    use crate::transcript::{AudioInput, Transcriber};
    let dir = models::models_dir();
    let model = models::whisper_model(&speech.model)?;
    if models::installed(&dir, model).is_none() {
        events(JobEvent::StageStarted { stage: Stage::Download });
    }
    let ev = events.clone();
    let progress = move |fraction| ev(JobEvent::Progress { stage: Stage::Download, fraction });
    let model_path = models::ensure(&dir, model, &progress).await?;
    events(JobEvent::StageStarted { stage: Stage::Transcribe });
    let (wav, speech, ev) = (wav.to_path_buf(), speech.clone(), events.clone());
    let transcript = blocking(move || {
        let recognizer = crate::whisper::WhisperTranscriber::new(&model_path, model.id, speech.use_gpu)?;
        let progress = |fraction| ev(JobEvent::Progress { stage: Stage::Transcribe, fraction });
        recognizer.transcribe(&AudioInput { path: wav, offset_s: 0.0 }, &speech, &progress)
    })
    .await?;
    events(JobEvent::StageFinished { stage: Stage::Transcribe });
    Ok(transcript)
}

#[cfg(not(feature = "whisper"))]
async fn transcribe(_wav: &Path, _speech: &TranscribeOptions, _events: &Events) -> Result<Transcript> {
    Err(Error::NotImplemented("transcription in this build (cargo feature `whisper`); pass a transcript instead"))
}

/// One VOD through the whole pipeline: [`prepare`], then selection and the requested outputs. Stages whose
/// artifacts are already in the project folder are skipped (the judge's log resumes window by window).
pub async fn run(
    job: &Job,
    provider: &dyn LlmProvider,
    opts: &RunOptions,
    events: Events,
) -> Result<(RunSummary, Vec<Moment>)> {
    let Prepared { project, media, transcript, envelope } = prepare(&job.vod, opts, &events).await?;
    let ev = events.clone();
    let started = move |stage| ev(JobEvent::StageStarted { stage });
    let ev = events.clone();
    let finished = move |stage| ev(JobEvent::StageFinished { stage });
    let loudness = envelope.loudness();

    started(Stage::Select);
    let selection = Selection {
        criteria: &job.criteria,
        provider,
        model: job.model.clone(),
        strategy: job.strategy.clone(),
        rank: opts.rank.clone(),
        trim: opts.trim.clone(),
        temperature: opts.temperature,
    };
    let signals = MediaSignals {
        loudness: Some(&loudness),
        envelope: Some(&envelope),
        frame_rate: media.video.as_ref().map(|v| v.frame_rate),
        duration_s: media.duration_s,
    };
    let ev = events.clone();
    let progress = move |done: usize, total: usize| {
        ev(JobEvent::Progress { stage: Stage::Select, fraction: done as f32 / total.max(1) as f32 })
    };
    let (moments, report) = selection.run(&transcript, signals, Some(&project.dir), &progress).await?;
    write(&project.path(Project::MOMENTS), serde_json::to_string_pretty(&moments)?.as_bytes())?;
    finished(Stage::Select);

    started(Stage::Export);
    std::fs::create_dir_all(&opts.out_dir).map_err(|source| Error::Io { path: opts.out_dir.clone(), source })?;
    let stem = project.stem();
    let out = |suffix: &str| opts.out_dir.join(format!("{stem}.{suffix}"));
    let rate = media.video.as_ref().map(|v| v.frame_rate).unwrap_or(crate::media::FrameRate { num: 30, den: 1 });
    let (mut outputs, mut montage) = (vec![], None);
    for request in &job.outputs {
        let path = match request {
            OutputRequest::Transcript { format } => {
                let ext = match format {
                    TranscriptFormat::Srt => "srt",
                    TranscriptFormat::Vtt => "vtt",
                    TranscriptFormat::Txt => "txt",
                    TranscriptFormat::Json => "json",
                };
                let path = out(&format!("transcript.{ext}"));
                write(&path, transcript.export(*format)?.as_bytes())?;
                path
            }
            OutputRequest::Text { format } => {
                let (ext, text) = match format {
                    TextFormat::Markdown => ("md", moments_markdown(&format!("{stem}: moments"), &moments, rate)),
                    TextFormat::Csv => ("csv", moments_csv(&moments, rate)),
                    TextFormat::Json => ("json", serde_json::to_string_pretty(&moments)?),
                };
                let path = out(&format!("moments.{ext}"));
                write(&path, text.as_bytes())?;
                path
            }
            OutputRequest::Selects { format, gap_s } => {
                let timeline = Timeline::selects(&format!("{stem} selects"), &media, &moments, *gap_s)?;
                export_timeline(&timeline, *format, &out("selects.xml"))?
            }
            OutputRequest::Montage { target_s, format, bumper, preview_render } => {
                if *preview_render {
                    return Err(Error::NotImplemented("montage preview render"));
                }
                let bumper_media = match &bumper.source {
                    BumperSource::None => None,
                    BumperSource::File { path } => {
                        let (tools, path) = (opts.tools.clone(), path.clone());
                        Some(blocking(move || tools.probe(&path)).await?)
                    }
                    BumperSource::Generated { .. } => return Err(Error::NotImplemented("generated bumpers")),
                };
                let b = bumper_media.as_ref().map(|m| Bumper {
                    media: m,
                    length_s: bumper.length_s,
                    at_ends: bumper.at_ends,
                });
                let timeline = Timeline::montage(&format!("{stem} montage"), &media, &moments, *target_s, b)?;
                let n = timeline.markers.len();
                montage = Some(MontageSummary { moments: n, airtime_s: timeline.duration_s() });
                export_timeline(&timeline, *format, &out("montage.xml"))?
            }
            OutputRequest::Clips { .. } => return Err(Error::NotImplemented("review clips")),
        };
        outputs.push(path);
    }
    finished(Stage::Export);
    events(JobEvent::Done);

    let summary = RunSummary {
        vod: job.vod.clone(),
        project_dir: project.dir.clone(),
        media,
        selection: report,
        moments: moments.len(),
        outputs,
        montage,
    };
    Ok((summary, moments))
}

fn export_timeline(timeline: &Timeline, format: TimelineFormat, path: &Path) -> Result<PathBuf> {
    let exporter = match format {
        TimelineFormat::Fcp7Xml => Fcp7Xml,
        TimelineFormat::Fcpxml => return Err(Error::NotImplemented("FCPXML export")),
        TimelineFormat::Edl => return Err(Error::NotImplemented("EDL export")),
        TimelineFormat::Otio => return Err(Error::NotImplemented("OTIO export")),
    };
    let path = path.with_extension(exporter.file_extension());
    let mut bytes = Vec::new();
    exporter.export(timeline, &mut bytes)?;
    write(&path, &bytes)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use axum::http::StatusCode;
    use serde_json::{Value, json};

    use super::*;
    use crate::llm::mock;
    use crate::llm::{ProviderConfig, ProviderKind};
    use crate::testutil;
    use crate::timeline::BumperSettings;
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
        Transcript { model: "test".into(), language: None, segments }
    }

    fn judge() -> mock::Reply {
        Box::new(|path, body| match path {
            "/api/show" => (StatusCode::OK, json!({"capabilities": ["completion"], "model_info": {}})),
            "/api/chat" => {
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

    #[tokio::test(flavor = "multi_thread")]
    async fn a_vod_runs_end_to_end_and_resumes() {
        let dir = testutil::scratch_dir("pipeline");
        let Some(vod) = test_video(&dir) else { return };
        let transcript_path = dir.join("transcript_in.json");
        std::fs::write(&transcript_path, transcript().export(TranscriptFormat::Json).unwrap()).unwrap();
        let (base, log) = mock::serve(judge()).await;
        let cfg = ProviderConfig {
            name: "Ollama (local)".into(),
            kind: ProviderKind::Ollama,
            base_url: base,
            keychain_entry: None,
        };
        let provider = cfg.connect(None).unwrap();
        let job = Job {
            id: "test".into(),
            vod: vod.clone(),
            criteria: Criteria::default_preset(),
            strategy: SelectionStrategy::default(),
            model: "ollama/judge:9b".parse().unwrap(),
            outputs: vec![
                OutputRequest::Transcript { format: TranscriptFormat::Srt },
                OutputRequest::Text { format: TextFormat::Markdown },
                OutputRequest::Selects { format: TimelineFormat::Fcp7Xml, gap_s: 1.0 },
                OutputRequest::Montage {
                    target_s: 300.0,
                    format: TimelineFormat::Fcp7Xml,
                    bumper: BumperSettings { source: BumperSource::None, length_s: 0.0, at_ends: false },
                    preview_render: false,
                },
            ],
        };
        let opts = RunOptions { transcript: Some(transcript_path), ..RunOptions::new(dir.join("out")) };
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let record = seen.clone();
        let events: Events = Arc::new(move |e| record.lock().unwrap().push(serde_json::to_value(&e).unwrap()));
        let (summary, moments) = run(&job, provider.as_ref(), &opts, events).await.unwrap();

        // The project folder sits next to the VOD and holds every stage's artifacts.
        assert_eq!(summary.project_dir, dir.join("clip.vodstudio"));
        for name in [Project::PROBE, Project::TRANSCRIPT, Project::AUDIO, Project::ENVELOPE, Project::MOMENTS] {
            assert!(summary.project_dir.join(name).is_file(), "{name}");
        }
        let env = Envelope::load(&summary.project_dir.join(Project::ENVELOPE)).unwrap();
        assert!((env.db.len() as i64 - 15_000).abs() <= 5, "{}", env.db.len());

        // Windows at 0, 60 and 120 s; one moment (picked by two windows), cut on the 30 fps grid around its words.
        assert_eq!((summary.selection.windows, summary.moments), (3, 1));
        let cut = moments[0].pieces[0];
        assert!(cut.start <= 70.0 && cut.end >= 72.9 && cut.len() <= 25.5, "{cut:?}");
        assert!(((cut.start * 30.0) - (cut.start * 30.0).round()).abs() < 1e-6);

        let names: Vec<String> =
            summary.outputs.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["clip.transcript.srt", "clip.moments.md", "clip.selects.xml", "clip.montage.xml"]);
        for p in &summary.outputs {
            assert!(p.is_file(), "{}", p.display());
        }
        let xml = std::fs::read_to_string(&summary.outputs[3]).unwrap();
        assert!(xml.contains("<name>clip montage</name>") && xml.contains("<timebase>30</timebase>"));
        assert_eq!(summary.montage.as_ref().map(|m| m.moments), Some(1));
        let events: Vec<Value> = seen.lock().unwrap().clone();
        assert!(events.iter().any(|e| e["event"] == "progress" && e["stage"] == "extract_audio"));
        assert_eq!(events.last().unwrap()["event"], "done");

        // Again: audio, signals and verdicts come from the project folder.
        let calls = log.bodies("/api/chat").len();
        let wav_time = std::fs::metadata(summary.project_dir.join(Project::AUDIO)).unwrap().modified().unwrap();
        let opts = RunOptions { transcript: None, ..opts };
        let (again, _) = run(&job, provider.as_ref(), &opts, Arc::new(|_| {})).await.unwrap();
        assert_eq!(log.bodies("/api/chat").len(), calls);
        assert_eq!(std::fs::metadata(again.project_dir.join(Project::AUDIO)).unwrap().modified().unwrap(), wav_time);
        assert_eq!(again.moments, 1);
    }
}
