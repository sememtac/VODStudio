//! `vodstudio`: the engine from a terminal, a script or an agent. With `--json`, every command prints one JSON
//! value on stdout (errors as `{"error": "..."}`), so agents never have to parse prose.

use std::io::IsTerminal;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Context;
use clap::{Parser, Subcommand, ValueEnum};
use serde_json::json;
use vodstudio_core::cancel::CancelToken;
use vodstudio_core::criteria::Criteria;
use vodstudio_core::eval::{EvalOptions, Hits, evaluate, load_reference};
use vodstudio_core::llm::{ModelRef, ProviderConfig};
use vodstudio_core::media::{FrameRate, MediaTools};
use vodstudio_core::moments::{Moment, Span};
use vodstudio_core::output::{OutputRequest, TextFormat, timecode};
use vodstudio_core::pipeline::{
    Events, Job, JobEvent, RunOptions, RunRequest, RunSummary, SelectionStrategy, run_request,
};
use vodstudio_core::resources::{Fit, Resources};
use vodstudio_core::select::parse_stamp;
use vodstudio_core::timeline::{BumperSettings, BumperSource, TimelineFormat};
use vodstudio_core::transcript::{Transcript, TranscriptFormat};

#[derive(Parser)]
#[command(name = "vodstudio", version, about = "Find the best moments in your VODs")]
struct Cli {
    /// Print machine-readable JSON (for scripts and agents).
    #[arg(long, global = true)]
    json: bool,
    /// Also print what each stage does: chunks transcribed, windows judged, files written (all of it also goes
    /// to the run log, in the job file and in Work/run.log).
    #[arg(long, short, global = true)]
    verbose: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// List the built-in selection criteria presets.
    Presets {
        /// Print this preset's full system prompt instead.
        #[arg(long, value_name = "ID")]
        prompt: Option<String>,
    },
    /// Convert a transcript JSON (VODStudio's, or one whose words use `word`) to SRT, VTT, plain text or JSON.
    Transcript {
        input: PathBuf,
        #[arg(long, value_enum)]
        format: Format,
        /// Write here instead of stdout.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// List the models a provider offers (installed models, for local runtimes).
    Models {
        /// ollama, lmstudio, llamacpp, or any OpenAI-compatible server with --base-url.
        #[arg(long, default_value = "ollama")]
        provider: String,
        /// Base URL of an OpenAI-compatible server, including the version prefix (http://host:port/v1).
        #[arg(long)]
        base_url: Option<String>,
    },
    /// Show a VOD's duration, frame rate and streams (ffprobe).
    Probe { vod: PathBuf },
    /// Transcribe a VOD with whisper.cpp (speech models are downloaded on first use, checked against their SHA-256).
    Transcribe {
        vod: PathBuf,
        #[command(flatten)]
        speech: SpeechArgs,
        /// Folder for the stages' artifacts [default: <VOD name>/Work next to the VOD].
        #[arg(long)]
        work: Option<PathBuf>,
        /// Also write the transcript here, in --format.
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "srt")]
        format: Format,
    },
    /// The whole pipeline on one VOD: transcript, ranked moments, a selects and a montage timeline (FCP7 XML for
    /// Resolve and Premiere) and a Markdown list. Results go to <VOD name>/Edit and /Analysis.
    Run {
        vod: PathBuf,
        #[command(flatten)]
        select: SelectArgs,
        /// Put the <VOD name> output folder here [default: next to the VOD].
        #[arg(long)]
        out: Option<PathBuf>,
        /// Montage airtime (m:ss or seconds): the best moments until it's reached, in stream order.
        #[arg(long, default_value = "5:00")]
        montage: String,
        /// A clip to put between montage moments.
        #[arg(long)]
        bumper: Option<PathBuf>,
        /// Seconds between moments on the selects timeline.
        #[arg(long, default_value_t = 1.0)]
        gap: f64,
    },
    /// The stages that need no model: probe, transcript, audio extraction and signals, into the project folder.
    Prepare {
        vod: PathBuf,
        /// Use this transcript JSON instead of transcribing (VODStudio's, or one whose words use `word`).
        #[arg(long)]
        transcript: Option<PathBuf>,
        /// Folder for the stages' artifacts [default: <VOD name>/Work next to the VOD].
        #[arg(long)]
        work: Option<PathBuf>,
        #[command(flatten)]
        speech: SpeechArgs,
    },
    /// Run a job described in JSON: the desktop app's settings format (vod, criteria, model, outputs, ...).
    Job { request: PathBuf },
    /// Show free RAM and VRAM: what a local model can use (with --model, whether that model fits).
    Resources {
        /// provider/model to check, e.g. ollama/qwen3.5:9b.
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        base_url: Option<String>,
    },
    /// Find moments in a VOD and print them (best first); writes the moment list and run report to
    /// <VOD name>/Analysis, no timelines.
    Select {
        vod: PathBuf,
        #[command(flatten)]
        select: SelectArgs,
    },
    /// Score moments against a reference: moments picked by hand (or published) for the same VOD.
    Eval {
        /// A run's moments: its job file (<VOD name>.vodstudio) or output folder, or a moments JSON list.
        moments: PathBuf,
        /// JSON array of {"label", "start", "end"} or {"label", "spans": [{"start", "end"}, ...]}.
        #[arg(long)]
        reference: PathBuf,
        /// Transcript, to place the quotes of moments that don't carry their position.
        #[arg(long)]
        transcript: Option<PathBuf>,
        /// Also score the montage of this airtime (m:ss or seconds).
        #[arg(long)]
        montage: Option<String>,
        /// Bumper length between montage moments, seconds.
        #[arg(long, default_value_t = 0.0)]
        bumper: f64,
        /// Also score the top N moments, for each N (comma-separated).
        #[arg(long, value_delimiter = ',', default_values_t = [10, 20, 50])]
        top: Vec<usize>,
    },
    /// Run the local API for agents and scripts (loopback only).
    Serve {
        #[arg(long, default_value = "127.0.0.1:7878")]
        addr: SocketAddr,
    },
}

#[derive(clap::Args)]
struct SelectArgs {
    /// Criteria: a built-in preset id (see `presets`) or a preset TOML file.
    #[arg(long, default_value = "default")]
    preset: String,
    /// provider/model, e.g. ollama/qwen3.5:9b (see `models`).
    #[arg(long)]
    model: String,
    /// Base URL for the provider (an OpenAI-compatible server that isn't built in, or Ollama elsewhere).
    #[arg(long)]
    base_url: Option<String>,
    /// Use this transcript JSON instead of transcribing (VODStudio's, or one whose words use `word`).
    #[arg(long)]
    transcript: Option<PathBuf>,
    /// Folder for the stages' artifacts [default: <VOD name>/Work in the output folder].
    #[arg(long)]
    work: Option<PathBuf>,
    #[command(flatten)]
    speech: SpeechArgs,
}

/// How to transcribe when there's no transcript yet.
#[derive(clap::Args)]
struct SpeechArgs {
    /// Speech model: tiny, base, small, small-q5_1, medium-q5_0, large-v3-turbo(-q5_0/-q8_0)
    /// [default: small, large-v3-turbo with CUDA].
    #[arg(long)]
    speech_model: Option<String>,
    /// Spoken language (en, de, ja, ...) [default: detected].
    #[arg(long)]
    language: Option<String>,
    /// Names and words the recognizer should expect, comma-separated (who's on the stream, game terms).
    #[arg(long)]
    vocab: Option<String>,
    /// Transcribe on the CPU even when a GPU build is available.
    #[arg(long)]
    cpu: bool,
    /// Only the part of the VOD from here (h:mm:ss or seconds); its results get their own folder.
    #[arg(long)]
    from: Option<String>,
    /// Only the part of the VOD up to here (h:mm:ss or seconds) [default: the end].
    #[arg(long)]
    to: Option<String>,
}

impl SpeechArgs {
    fn apply(self, opts: &mut RunOptions) -> anyhow::Result<()> {
        let stamp =
            |flag: &str, s: &str| parse_stamp(s).with_context(|| format!("--{flag} {s:?}: use h:mm:ss or seconds"));
        opts.segment = match (&self.from, &self.to) {
            (None, None) => None,
            (from, to) => Some(Span {
                start: from.as_deref().map(|s| stamp("from", s)).transpose()?.unwrap_or(0.0),
                end: to.as_deref().map(|s| stamp("to", s)).transpose()?.unwrap_or(f64::INFINITY),
            }),
        };
        if let Some(m) = self.speech_model {
            opts.speech.model = m;
        }
        opts.speech.language = self.language;
        opts.speech.vocabulary = self
            .vocab
            .iter()
            .flat_map(|v| v.split(','))
            .map(|w| w.trim().to_string())
            .filter(|w| !w.is_empty())
            .collect();
        opts.speech.use_gpu = !self.cpu;
        Ok(())
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Format {
    Srt,
    Vtt,
    Txt,
    Json,
}

impl From<Format> for TranscriptFormat {
    fn from(f: Format) -> Self {
        match f {
            Format::Srt => Self::Srt,
            Format::Vtt => Self::Vtt,
            Format::Txt => Self::Txt,
            Format::Json => Self::Json,
        }
    }
}

/// `--verbose`: stage details on stderr.
static VERBOSE: AtomicBool = AtomicBool::new(false);

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    VERBOSE.store(cli.verbose, Ordering::Relaxed);
    match run(cli.cmd, cli.json).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if cli.json {
                println!("{}", json!({ "error": format!("{e:#}") }));
            } else {
                eprintln!("error: {e:#}");
            }
            ExitCode::from(2)
        }
    }
}

async fn run(cmd: Cmd, as_json: bool) -> anyhow::Result<()> {
    match cmd {
        Cmd::Presets { prompt: Some(id) } => {
            let c = Criteria::builtin_presets()
                .into_iter()
                .find(|c| c.id == id)
                .with_context(|| format!("no preset {id:?}"))?;
            if as_json {
                println!("{}", json!({ "id": c.id, "system_prompt": c.system_prompt() }));
            } else {
                println!("{}", c.system_prompt());
            }
        }
        Cmd::Presets { prompt: None } => {
            let all = Criteria::builtin_presets();
            if as_json {
                println!("{}", serde_json::to_string_pretty(&all)?);
            } else {
                for c in all {
                    println!("{:<10} {}\n           {}", c.id, c.name, c.description);
                }
            }
        }
        Cmd::Transcript { input, format, out } => {
            let rendered = Transcript::load(&input)?.export(format.into())?;
            match out {
                Some(path) => {
                    std::fs::write(&path, rendered).with_context(|| format!("writing {}", path.display()))?;
                    if as_json {
                        println!("{}", json!({ "written": path }));
                    }
                }
                None => print!("{rendered}"),
            }
        }
        Cmd::Models { provider, base_url } => {
            let provider = ProviderConfig::resolve(&provider, base_url.as_deref())?.connect(None)?;
            let models = provider.list_models().await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&models)?);
            } else {
                for m in models {
                    let size = m.size_bytes.map(|b| format!("{:.1} GB", b as f64 / 1e9)).unwrap_or_default();
                    println!("{:<40} {size}", m.id);
                }
            }
        }
        Cmd::Probe { vod } => {
            let info = MediaTools::default().probe(&vod)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&info)?);
            } else {
                println!("{}: {:.1} s", info.path.display(), info.duration_s);
                if let Some(v) = &info.video {
                    let rate = v.frame_rate;
                    println!(
                        "video: {} {}x{} at {}/{} fps ({:.3})",
                        v.codec,
                        v.width,
                        v.height,
                        rate.num,
                        rate.den,
                        rate.fps()
                    );
                }
                if let Some(a) = &info.audio {
                    println!(
                        "audio: {} {} Hz, {} ch ({} audio streams)",
                        a.codec, a.sample_rate, a.channels, info.audio_streams
                    );
                }
            }
        }
        Cmd::Eval { moments, reference, transcript, montage, bumper, top } => {
            let moments: Vec<Moment> =
                if moments.is_dir() || moments.extension().is_some_and(|e| e == vodstudio_core::jobfile::EXTENSION) {
                    vodstudio_core::pipeline::load_results(&moments)?.moments
                } else {
                    let text =
                        std::fs::read_to_string(&moments).with_context(|| format!("reading {}", moments.display()))?;
                    serde_json::from_str(&text).with_context(|| format!("{}: not a moments list", moments.display()))?
                };
            let reference = load_reference(&reference)?;
            let transcript = transcript.map(|t| Transcript::load(&t)).transpose()?;
            let montage_s = montage
                .map(|m| parse_stamp(&m).with_context(|| format!("--montage {m:?}: use m:ss or seconds")))
                .transpose()?;
            let opts = EvalOptions { montage_s, bumper_s: bumper, tops: top, ..EvalOptions::default() };
            let r = evaluate(&moments, &reference, transcript.as_ref(), &opts);
            if as_json {
                println!("{}", serde_json::to_string_pretty(&r)?);
            } else {
                let line = |what: &str, h: &Hits| {
                    println!(
                        "{what:<14} {:>3} moments: lenient {:>2}/{}, pointed {:>2}/{}",
                        h.moments, h.lenient, r.reference, h.pointed, r.reference
                    )
                };
                line("all", &r.all);
                for h in &r.top {
                    line(&format!("top {}", h.moments), h);
                }
                if let Some(h) = &r.montage {
                    line("montage", h);
                }
                println!(
                    "quotes placed {}/{}, moments matching nothing {}, median length {:.1} s",
                    r.quotes_located, r.all.moments, r.unmatched_moments, r.median_length_s
                );
                println!("missed: {}", if r.missed.is_empty() { "none".into() } else { r.missed.join("; ") });
            }
        }
        Cmd::Transcribe { vod, speech, work, out, format } => {
            let mut opts = RunOptions { work_dir: work, cancel: cancel_on_ctrl_c(), ..RunOptions::default() };
            speech.apply(&mut opts)?;
            let p = vodstudio_core::pipeline::prepare(&vod, &opts, &progress_events()).await?;
            if let Some(path) = &out {
                std::fs::write(path, p.transcript.export(format.into())?)
                    .with_context(|| format!("writing {}", path.display()))?;
            }
            let words: usize = p.transcript.segments.iter().map(|s| s.words.len()).sum();
            let transcript = p.project.path(vodstudio_core::pipeline::Project::TRANSCRIPT);
            if as_json {
                let summary = json!({
                    "transcript": transcript, "written": out, "model": p.transcript.model,
                    "segments": p.transcript.segments.len(), "words": words,
                });
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!(
                    "{}: {} segments, {words} words -> {}",
                    p.transcript.model,
                    p.transcript.segments.len(),
                    transcript.display()
                );
            }
        }
        Cmd::Run { vod, select, out, montage, bumper, gap } => {
            let target_s =
                parse_stamp(&montage).with_context(|| format!("--montage {montage:?}: use m:ss or seconds"))?;
            let bumper = BumperSettings {
                source: bumper.map_or(BumperSource::None, |path| BumperSource::File { path }),
                length_s: 0.0,
                at_ends: false,
            };
            let outputs = vec![
                OutputRequest::Transcript { format: TranscriptFormat::Srt },
                OutputRequest::Transcript { format: TranscriptFormat::Json },
                OutputRequest::Text { format: TextFormat::Markdown },
                OutputRequest::Text { format: TextFormat::Json },
                OutputRequest::Selects { format: TimelineFormat::Fcp7Xml, gap_s: gap },
                OutputRequest::Montage { target_s, format: TimelineFormat::Fcp7Xml, bumper, preview_render: false },
            ];
            let (summary, _) = run_pipeline(vod, select, out, outputs).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                print_summary(&summary);
                for p in &summary.outputs {
                    println!("  {}", p.display());
                }
            }
        }
        Cmd::Prepare { vod, transcript, work, speech } => {
            let mut opts =
                RunOptions { work_dir: work, transcript, cancel: cancel_on_ctrl_c(), ..RunOptions::default() };
            speech.apply(&mut opts)?;
            let p = vodstudio_core::pipeline::prepare(&vod, &opts, &progress_events()).await?;
            let words: usize = p.transcript.segments.iter().map(|s| s.words.len()).sum();
            let report = json!({
                "output_dir": p.project.root,
                "work_dir": p.project.work,
                "media": p.media,
                "transcript": { "segments": p.transcript.segments.len(), "words": words },
                "envelope_s": p.envelope.duration_s(),
            });
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "{} segments, {words} words; envelope {:.0} s",
                    p.transcript.segments.len(),
                    p.envelope.duration_s()
                );
                println!("work folder: {}", p.project.work.display());
            }
        }
        Cmd::Job { request } => {
            let text = std::fs::read_to_string(&request).with_context(|| format!("reading {}", request.display()))?;
            let req: RunRequest =
                serde_json::from_str(&text).with_context(|| format!("{}: not a run request", request.display()))?;
            let (summary, _) = run_request(req, progress_events(), cancel_on_ctrl_c()).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                print_summary(&summary);
                for p in &summary.outputs {
                    println!("  {}", p.display());
                }
            }
        }
        Cmd::Resources { model, base_url } => {
            let r = Resources::read();
            let fit = match &model {
                Some(m) => {
                    let m: ModelRef = m.parse()?;
                    let provider = ProviderConfig::resolve(&m.provider, base_url.as_deref())?.connect(None)?;
                    let size = provider
                        .list_models()
                        .await?
                        .into_iter()
                        .find(|x| x.id == m.model)
                        .and_then(|x| x.size_bytes)
                        .with_context(|| format!("{m}: not installed, or its size is unknown"))?;
                    Some((size, r.fit(size)))
                }
                None => None,
            };
            if as_json {
                let (bytes, fit) = fit.map_or((None, None), |(b, f)| (Some(b), Some(f)));
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({ "resources": r, "model_bytes": bytes, "fit": fit }))?
                );
            } else {
                println!(
                    "RAM: {:.1} GB available of {:.1} GB",
                    r.ram_available_mb as f64 / 1024.0,
                    r.ram_total_mb as f64 / 1024.0
                );
                for g in &r.gpus {
                    let free = g.total_mb.saturating_sub(g.used_mb) as f64 / 1024.0;
                    println!("GPU: {} ({free:.1} GB free of {:.1} GB)", g.name, g.total_mb as f64 / 1024.0);
                }
                if let Some((bytes, fit)) = fit {
                    let gb = bytes as f64 / 1e9;
                    match fit {
                        Fit::Gpu => println!("model ({gb:.1} GB): fits on the GPU"),
                        Fit::Split { ram_mb } => println!(
                            "model ({gb:.1} GB): about {:.1} GB would run from RAM (slower)",
                            ram_mb as f64 / 1024.0
                        ),
                        Fit::TooBig { short_mb } => println!(
                            "model ({gb:.1} GB): {:.1} GB short; loading it would page other programs out",
                            short_mb as f64 / 1024.0
                        ),
                    }
                }
            }
        }
        Cmd::Select { vod, select } => {
            let (summary, moments) = run_pipeline(vod, select, None, vec![]).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&moments)?);
            } else {
                print_summary(&summary);
                let rate = summary.media.video.as_ref().map_or(FrameRate { num: 30, den: 1 }, |v| v.frame_rate);
                for m in &moments {
                    let (a, b) = (m.pieces[0].start, m.pieces[m.pieces.len() - 1].end);
                    println!(
                        "{:>3}  {}  {:>4.1}s  {} {}  {}",
                        m.rank,
                        timecode(a, rate),
                        b - a,
                        m.score,
                        m.category,
                        m.title
                    );
                }
            }
        }
        Cmd::Serve { addr } => vodstudio_server::serve(addr).await?,
    }
    Ok(())
}

/// Runs the pipeline with progress on stderr (when it's a terminal); `out` is the output base folder.
async fn run_pipeline(
    vod: PathBuf,
    args: SelectArgs,
    out: Option<PathBuf>,
    outputs: Vec<OutputRequest>,
) -> anyhow::Result<(RunSummary, Vec<Moment>)> {
    let criteria = Criteria::resolve(&args.preset)?;
    let model: ModelRef = args.model.parse()?;
    let provider = ProviderConfig::resolve(&model.provider, args.base_url.as_deref())?.connect(None)?;
    let job = Job { id: "cli".into(), vod, criteria, strategy: SelectionStrategy::default(), model, outputs };
    let mut opts = RunOptions {
        output_base: out,
        work_dir: args.work,
        transcript: args.transcript,
        cancel: cancel_on_ctrl_c(),
        ..RunOptions::default()
    };
    args.speech.apply(&mut opts)?;
    Ok(vodstudio_core::pipeline::run(&job, provider.as_ref(), &opts, progress_events()).await?)
}

/// Stage names and progress on stderr when it's a terminal (stdout stays clean for --json); with `--verbose`,
/// what each stage does as well, terminal or not.
fn progress_events() -> Events {
    let (tty, verbose) = (std::io::stderr().is_terminal(), VERBOSE.load(Ordering::Relaxed));
    Arc::new(move |e| {
        if let JobEvent::Detail { stage, message } = &e {
            if verbose {
                eprintln!("{}{stage:?}: {message}", if tty { "\r\x1b[K" } else { "" });
            }
            return;
        }
        if !tty {
            return;
        }
        match e {
            JobEvent::StageStarted { stage } => eprintln!("{stage:?}..."),
            JobEvent::Progress { stage, fraction, detail } => {
                eprint!("\r\x1b[K{stage:?} {:>3.0}% {}", fraction * 100.0, detail.unwrap_or_default())
            }
            JobEvent::Note { message } => eprintln!("\r\x1b[K{message}"),
            JobEvent::StageFinished { .. } => eprint!("\r\x1b[K"),
            JobEvent::Failed { stage, message } => eprintln!("{stage:?} failed: {message}"),
            JobEvent::Detail { .. } | JobEvent::Heard { .. } | JobEvent::Log { .. } | JobEvent::Done => {}
        }
    })
}

fn print_summary(s: &RunSummary) {
    let r = &s.selection;
    println!(
        "{} windows judged ({} failed), {} candidates, {} grounded, {} moments; {} + {} tokens",
        r.windows, r.failed_windows, r.candidates, r.grounded, r.moments, r.input_tokens, r.output_tokens
    );
    if let Some(m) = &s.montage {
        println!("montage: {} moments, {:.0}:{:02.0}", m.moments, (m.airtime_s / 60.0).floor(), m.airtime_s % 60.0);
    }
    println!("output folder: {}", s.output_dir.display());
    if let Some(job) = &s.job_file {
        println!("job file: {}", job.display());
    }
}

/// A token that the first Ctrl-C cancels (the run stops at the next safe point and can be resumed); a second
/// Ctrl-C quits at once.
fn cancel_on_ctrl_c() -> CancelToken {
    let token = CancelToken::new();
    let t = token.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            eprintln!("\nStopping after the current step (Ctrl-C again to quit now)...");
            t.cancel();
            if tokio::signal::ctrl_c().await.is_ok() {
                std::process::exit(130);
            }
        }
    });
    token
}
