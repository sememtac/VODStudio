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
use vodstudio_core::catalog::{self, Found, Kind, Place, Source, Variant};
use vodstudio_core::eval::{EvalOptions, Hits, evaluate, load_reference};
use vodstudio_core::llm::keys::{self, KeySource};
use vodstudio_core::llm::{self, InstallProgress, ModelRef, ProviderConfig};
use vodstudio_core::logging::{RecordKind, error_chain};
use vodstudio_core::media::{FrameRate, MediaTools};
use vodstudio_core::moments::{Moment, Span};
use vodstudio_core::output::{OutputRequest, timecode};
use vodstudio_core::pipeline::{Events, JobEvent, RunOptions, RunRequest, RunSummary, run_request};
use vodstudio_core::profile::Profile;
use vodstudio_core::resources::{Fit, Resources};
use vodstudio_core::select::{can_see, parse_stamp};
use vodstudio_core::settings::{self, Settings};
use vodstudio_core::store::{self, Stored};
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
    /// Settings profile: the language models set up, where speech models are kept, GPU use (see `settings`)
    /// [default: the one in use].
    #[arg(long, global = true, value_name = "ID")]
    settings: Option<String>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// List the profiles (saved settings: what to find, model, speech, outputs): VODStudio's and yours.
    Profiles {
        /// Print this profile's full system prompt instead (an id or a profile TOML file).
        #[arg(long, value_name = "ID")]
        prompt: Option<String>,
        /// Print this profile as TOML instead: a start for one of your own (save it in the profiles folder).
        #[arg(long, value_name = "ID", conflicts_with = "prompt")]
        show: Option<String>,
    },
    /// List the settings profiles (what this installation runs: the language models set up, where speech models
    /// are kept, GPU use), show one, or pick the one in use.
    Settings {
        /// Print this settings profile as TOML instead.
        #[arg(long, value_name = "ID")]
        show: Option<String>,
        /// Make this settings profile the one in use.
        #[arg(long = "use", value_name = "ID", conflicts_with = "show")]
        pick: Option<String>,
    },
    /// Old name for `models --kind speech` (kept for one release): the speech models in the folder of the settings in
    /// use, or downloading or deleting one.
    Speech {
        /// Download this speech model (voice activity detection's comes along), checked against its SHA-256.
        #[arg(long, value_name = "ID", conflicts_with = "delete")]
        download: Option<String>,
        /// Delete this speech model's file; the settings in use stop offering it.
        #[arg(long, value_name = "ID")]
        delete: Option<String>,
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
    /// The model catalog: installed models (the default), the recommended ones, a search, a found model's variants;
    /// install or delete one. Language models are Ollama's; speech models (--kind speech) are whisper.cpp files.
    Models {
        /// language (Ollama's models), vision (language models with vision support, set up to describe frames) or
        /// speech (whisper.cpp files).
        #[arg(long, value_enum, default_value = "language")]
        kind: KindArg,
        /// ollama, lmstudio, llamacpp, or any OpenAI-compatible server with --base-url (language models).
        #[arg(long, default_value = "ollama")]
        provider: String,
        /// Base URL of an OpenAI-compatible server, including the version prefix (http://host:port/v1).
        #[arg(long)]
        base_url: Option<String>,
        /// The recommended models, each with whether it fits this PC (nothing else running).
        #[arg(long, conflicts_with_all = ["search", "variants", "install", "delete"])]
        suggested: bool,
        /// Search: Ollama's library, then Hugging Face's GGUF repositories (language; known uploaders first), the
        /// official whisper.cpp families (speech).
        #[arg(long, value_name = "QUERY", conflicts_with_all = ["variants", "install", "delete"])]
        search: Option<String>,
        /// With --search: only this source (every one of the kind's when absent).
        #[arg(long, value_enum, requires = "search")]
        source: Option<SourceArg>,
        /// A found model's variants, each with its size and fit: an Ollama library model (its tags), a Hugging Face
        /// repository (owner/name) or a speech family.
        #[arg(long, value_name = "NAME", conflicts_with_all = ["install", "delete"])]
        variants: Option<String>,
        /// Install a model: an Ollama tag (qwen3.5:9b, hf.co/<repo>:<quant>) or a speech model (small,
        /// hf.co/<repo>:<file>.bin).
        #[arg(long, value_name = "ID", alias = "pull", conflicts_with = "delete")]
        install: Option<String>,
        /// Delete a model; the settings in use stop offering it.
        #[arg(long, value_name = "ID")]
        delete: Option<String>,
        /// Ask a language model one question that needs a structured answer, as a run does (a local runtime loads
        /// it), and whether it reads pictures: its runtime says, or it is shown two test pictures to name.
        #[arg(long, value_name = "MODEL", conflicts_with_all = ["suggested", "search", "variants", "install", "delete"])]
        test: Option<String>,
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
    /// The whole pipeline on one VOD with a profile: transcript, ranked moments and the profile's outputs (by
    /// default a montage and a selects timeline in FCP7 XML for Resolve and Premiere, a Markdown list and SRT
    /// subtitles), in <VOD name>/Edit and /Analysis.
    Run {
        vod: PathBuf,
        #[command(flatten)]
        select: SelectArgs,
        /// Put the <VOD name> output folder here [default: next to the VOD].
        #[arg(long)]
        out: Option<PathBuf>,
        /// Montage airtime (m:ss or seconds): the best moments until it's reached, in stream order [default: the
        /// profile's; adds a montage when the profile has none].
        #[arg(long)]
        montage: Option<String>,
        /// A clip to put between montage moments.
        #[arg(long)]
        bumper: Option<PathBuf>,
        /// Seconds between moments on the selects timeline [default: the profile's].
        #[arg(long)]
        gap: Option<f64>,
    },
    /// The stages that need no model: probe, transcript, audio extraction and signals, into the project folder.
    Prepare {
        vod: PathBuf,
        /// Use this transcript JSON instead of transcribing (VODStudio's, or one whose words use `word`).
        #[arg(long)]
        transcript: Option<PathBuf>,
        /// Name of the job: its output folder takes it [default: the VOD's file name].
        #[arg(long)]
        name: Option<String>,
        /// Folder for the stages' artifacts [default: Work/ in the output folder, next to the VOD].
        #[arg(long)]
        work: Option<PathBuf>,
        #[command(flatten)]
        speech: SpeechArgs,
    },
    /// Run a request described in JSON, as the desktop app sends it and job files keep it: the VOD (its segment,
    /// output folder, transcript) and a profile's fields (name, criteria, model, speech, outputs, ...).
    Job { request: PathBuf },
    /// Check a run request (JSON, as `job` reads it) without running it: what keeps it from running.
    Check { request: PathBuf },
    /// An API key in the OS keychain (never in a file): `set` reads it from stdin (so it stays out of the shell's
    /// history), `status` says where the key comes from (keychain or environment variable), `delete` removes it.
    Key {
        #[arg(value_enum)]
        action: KeyAction,
        /// anthropic, openai, gemini, or custom with --base-url (another server: each keeps its own key).
        provider: String,
        /// The server's address, for one VODStudio doesn't know (https://api.deepseek.com).
        #[arg(long)]
        base_url: Option<String>,
    },
    /// Show free RAM and VRAM: what a local model can use (with --model, whether that model fits).
    Resources {
        /// provider/model to check, e.g. ollama/qwen3.5:9b.
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        base_url: Option<String>,
    },
    /// Find moments in a VOD and print them (best first); the job file keeps them, no other outputs are
    /// written.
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

#[derive(Clone, Copy, ValueEnum)]
enum KeyAction {
    Set,
    Status,
    Delete,
}

#[derive(clap::Args)]
struct SelectArgs {
    /// Settings: a profile id (see `profiles`) or a profile TOML file; the flags below override it.
    #[arg(long, default_value = "default")]
    profile: String,
    /// provider/model, e.g. ollama/qwen3.5:9b (see `models`) [default: the profile's].
    #[arg(long)]
    model: Option<String>,
    /// Base URL for the provider (an OpenAI-compatible server that isn't built in, or Ollama elsewhere).
    #[arg(long)]
    base_url: Option<String>,
    /// Use this transcript JSON instead of transcribing (VODStudio's, or one whose words use `word`).
    #[arg(long)]
    transcript: Option<PathBuf>,
    /// Name of the job: its output folder, job file and timelines take it [default: the VOD's file name].
    #[arg(long)]
    name: Option<String>,
    /// Folder for the stages' artifacts [default: Work/ in the output folder].
    #[arg(long)]
    work: Option<PathBuf>,
    /// About this VOD, for the model: what it is, who's on it, what's going on, running jokes, names it may mishear
    /// [default: the profile's].
    #[arg(long)]
    notes: Option<String>,
    /// Give each pick a second look: the model reads around its line again, knowing what was picked before it.
    /// What the two looks disagree on leaves the montage and stays in the lists, for review [default: the
    /// profile's].
    #[arg(long)]
    check: bool,
    /// With the second look, also read the screen: a model that reads pictures describes frames around each pick
    /// and the second look reads that with the transcript (turns the second look on) [default: the profile's].
    #[arg(long)]
    screen: bool,
    /// provider/model that describes the frames [default: the profile's, else the language model].
    #[arg(long)]
    vision_model: Option<String>,
    /// Base URL of the vision model's runtime, when it isn't where the settings say or the language model's.
    #[arg(long)]
    vision_base_url: Option<String>,
    /// Which sense proposes the moments: said (what was said: commentary, conversation), shown (what was shown:
    /// action, scoring; the whole video is watched, which takes far longer) or both [default: the profile's].
    #[arg(long)]
    lead: Option<vodstudio_core::senses::Lead>,
    /// Seconds between frames when the whole video is watched [default: the profile's].
    #[arg(long)]
    watch_every: Option<f64>,
    #[command(flatten)]
    speech: SpeechArgs,
}

/// How to transcribe when there's no transcript yet.
#[derive(clap::Args)]
struct SpeechArgs {
    /// Speech model: tiny, base, small, small-q5_1, medium-q5_0, large-v3-turbo(-q5_0/-q8_0), a downloaded
    /// fine-tune (hf.co/<repo>:<file>.bin) [default: the profile's].
    #[arg(long)]
    speech_model: Option<String>,
    /// Spoken language (en, de, ja, ...; auto: detected) [default: the profile's].
    #[arg(long)]
    language: Option<String>,
    /// Names and words the recognizer should expect, comma-separated (who's on the stream, game terms) [default:
    /// the profile's].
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
    /// The segment, and the speech settings given (the others stay as the profile has them).
    fn apply(self, request: &mut RunRequest) -> anyhow::Result<()> {
        let stamp =
            |flag: &str, s: &str| parse_stamp(s).with_context(|| format!("--{flag} {s:?}: use h:mm:ss or seconds"));
        request.segment = match (&self.from, &self.to) {
            (None, None) => None,
            (from, to) => Some(Span {
                start: from.as_deref().map(|s| stamp("from", s)).transpose()?.unwrap_or(0.0),
                end: to.as_deref().map(|s| stamp("to", s)).transpose()?.unwrap_or(f64::INFINITY),
            }),
        };
        let speech = &mut request.profile.speech;
        if let Some(m) = self.speech_model {
            speech.model = m;
        }
        if self.language.is_some() {
            speech.language = self.language;
        }
        if let Some(v) = self.vocab {
            speech.vocabulary = v.split(',').map(|w| w.trim().to_string()).filter(|w| !w.is_empty()).collect();
        }
        if self.cpu {
            speech.use_gpu = false;
        }
        Ok(())
    }
}

fn read_request(path: &std::path::Path) -> anyhow::Result<RunRequest> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("{}: not a run request", path.display()))
}

/// `profile` applied to all of `vod`, results next to it, with what `settings` decide filled in.
fn request_for(vod: PathBuf, profile: Profile, settings: &Settings) -> RunRequest {
    let mut request = RunRequest {
        vod,
        job_name: None,
        segment: None,
        output_base: None,
        transcript: None,
        models_dir: None,
        profile,
    };
    settings.apply(&mut request);
    request
}

/// The request a `run` or `select` describes: `--profile`, with the flags given over it.
fn request_from(
    vod: PathBuf,
    args: SelectArgs,
    out: Option<PathBuf>,
    settings: &Settings,
) -> anyhow::Result<(RunRequest, RunOptions)> {
    let mut profile = store::resolve::<Profile>(&args.profile, &store::dir::<Profile>())?;
    if let Some(model) = &args.model {
        profile.model = model.parse()?;
    }
    if args.base_url.is_some() {
        profile.base_url = args.base_url;
    }
    if let Some(notes) = args.notes {
        profile.criteria.context = notes;
    }
    if args.check || args.screen {
        profile.check.on = true;
    }
    if args.screen {
        profile.check.screen = true;
    }
    if let Some(vision) = &args.vision_model {
        profile.vision = Some(vision.parse()?);
    }
    if let Some(url) = &args.vision_base_url {
        profile.vision_base_url = Some(url.clone());
    }
    if let Some(lead) = args.lead {
        profile.lead = lead;
    }
    if let Some(every) = args.watch_every {
        profile.seeing.every_s = every;
    }
    if profile.model.model.is_empty() {
        anyhow::bail!("profile {:?} names no model: pass --model provider/model (see `models`)", args.profile);
    }
    let mut request = RunRequest {
        job_name: args.name,
        output_base: out,
        transcript: args.transcript,
        ..request_for(vod, profile, settings)
    };
    args.speech.apply(&mut request)?;
    let opts = RunOptions { work_dir: args.work, cancel: cancel_on_ctrl_c(), ..RunOptions::default() };
    Ok((request, opts))
}

/// `run`'s output flags over the profile's outputs: the montage's airtime (a montage is added when the profile has
/// none) and bumper, and the gap between the selects' moments.
fn override_outputs(
    outputs: &mut Vec<OutputRequest>,
    montage: Option<String>,
    bumper: Option<PathBuf>,
    gap: Option<f64>,
) -> anyhow::Result<()> {
    if let Some(m) = montage {
        let airtime = parse_stamp(&m).with_context(|| format!("--montage {m:?}: use m:ss or seconds"))?;
        let has = outputs.iter_mut().find_map(|o| match o {
            OutputRequest::Montage { target_s, .. } => Some(target_s),
            _ => None,
        });
        match has {
            Some(target_s) => *target_s = airtime,
            None => outputs.push(OutputRequest::Montage {
                target_s: airtime,
                format: TimelineFormat::Fcp7Xml,
                bumper: BumperSettings { source: BumperSource::None, length_s: 0.0, at_ends: false },
            }),
        }
    }
    for o in outputs.iter_mut() {
        match o {
            OutputRequest::Montage { bumper: b, .. } if bumper.is_some() => {
                b.source = BumperSource::File { path: bumper.clone().expect("checked") };
            }
            OutputRequest::Selects { gap_s, .. } if gap.is_some() => *gap_s = gap.expect("checked"),
            _ => {}
        }
    }
    Ok(())
}

/// `key`: stores, reports or deletes `provider`'s API key.
fn key(action: KeyAction, provider: &str, base_url: Option<&str>, as_json: bool) -> anyhow::Result<()> {
    // A known API's key is kept under its id, another server's under its address.
    let config = ProviderConfig::resolve(provider, base_url)?;
    let entry = config.keychain_entry.with_context(|| format!("{} takes no key: it's on this machine", config.name))?;
    let source = match action {
        KeyAction::Set => {
            if std::io::stdin().is_terminal() {
                eprint!("API key for {} (Enter to save): ", config.name);
            }
            let mut line = String::new();
            std::io::stdin().read_line(&mut line).context("reading the key from stdin")?;
            keys::set_api_key(&entry, &line)?;
            Some(KeySource::Keychain)
        }
        KeyAction::Status => keys::api_key(&entry)?.map(|(_, source)| source),
        KeyAction::Delete => {
            keys::delete_api_key(&entry)?;
            keys::api_key(&entry)?.map(|(_, source)| source)
        }
    };
    if as_json {
        println!("{}", json!({ "provider": provider, "keychain_entry": entry, "source": source }));
    } else {
        let name = &config.name;
        match source {
            Some(KeySource::Keychain) => println!("{name}: key in the OS keychain ({entry})"),
            Some(KeySource::Environment) => {
                println!("{name}: key from {}", keys::env_var(&entry).unwrap_or("the environment"))
            }
            None => println!("{name}: no key"),
        }
    }
    Ok(())
}

/// `profiles`: the list, one profile's system prompt, or one profile as TOML.
fn profiles(prompt: Option<String>, show: Option<String>, as_json: bool) -> anyhow::Result<()> {
    let dir = store::dir::<Profile>();
    if let Some(id) = prompt {
        let prompt = store::resolve::<Profile>(&id, &dir)?.criteria.system_prompt();
        if as_json {
            println!("{}", json!({ "id": id, "system_prompt": prompt }));
        } else {
            println!("{prompt}");
        }
    } else if let Some(id) = show {
        let p = store::resolve::<Profile>(&id, &dir)?;
        if as_json {
            println!("{}", serde_json::to_string_pretty(&p)?);
        } else {
            print!("{}", p.to_toml()?);
        }
    } else {
        let list = store::list::<Profile>(&dir);
        if as_json {
            let all = json!({ "folder": dir, "profiles": list.profiles, "problems": list.problems });
            println!("{}", serde_json::to_string_pretty(&all)?);
        } else {
            for e in &list.profiles {
                let from = match (e.shipped, e.saved) {
                    (true, false) => "VODStudio's",
                    (true, true) => "VODStudio's, changed",
                    _ => "yours",
                };
                let model =
                    if e.profile.model.model.is_empty() { "no model".into() } else { e.profile.model.to_string() };
                println!("{:<16} {} ({from}; {model})", e.id, e.profile.name);
            }
            for p in &list.problems {
                eprintln!("couldn't read {p}");
            }
            println!("Your profiles: {}", dir.display());
        }
    }
    Ok(())
}

/// Which kind of model `models` is about.
#[derive(Clone, Copy, ValueEnum)]
enum KindArg {
    /// Language models, which Ollama runs.
    Language,
    /// Vision models: language models with vision support, set up to describe frames.
    Vision,
    /// Speech models, whisper.cpp files.
    Speech,
}

impl From<KindArg> for Kind {
    fn from(kind: KindArg) -> Self {
        match kind {
            KindArg::Language => Kind::Language,
            KindArg::Vision => Kind::Vision,
            KindArg::Speech => Kind::Speech,
        }
    }
}

/// Where `models --search` looks.
#[derive(Clone, Copy, ValueEnum)]
enum SourceArg {
    /// ollama.com's library (language models).
    Ollama,
    /// huggingface.co (language models, whisper.cpp fine-tunes).
    #[value(name = "huggingface")]
    HuggingFace,
    /// The official whisper.cpp files.
    #[value(name = "whisper.cpp")]
    WhisperCpp,
}

impl From<SourceArg> for Source {
    fn from(source: SourceArg) -> Self {
        match source {
            SourceArg::Ollama => Source::OllamaLibrary,
            SourceArg::HuggingFace => Source::HuggingFace,
            SourceArg::WhisperCpp => Source::WhisperCpp,
        }
    }
}

/// `models`' flags.
struct ModelsArgs {
    kind: KindArg,
    provider: String,
    base_url: Option<String>,
    suggested: bool,
    search: Option<String>,
    source: Option<SourceArg>,
    variants: Option<String>,
    install: Option<String>,
    delete: Option<String>,
    test: Option<String>,
}

/// `models`: the catalog. Installed models, the recommended ones, a search, a found model's variants; installing or
/// deleting one, an Ollama model or a speech file.
async fn models_cmd(
    args: ModelsArgs,
    settings: &Settings,
    settings_id: Option<&str>,
    as_json: bool,
) -> anyhow::Result<()> {
    let kind = Kind::from(args.kind);
    if args.test.is_some() && kind == Kind::Speech {
        anyhow::bail!("--test asks a language model");
    }
    if args.suggested {
        return print_variants(&catalog::recommended(kind, &Resources::read()), as_json);
    }
    if let Some(query) = &args.search {
        let found = catalog::search(kind, query, args.source.map(Source::from)).await?;
        return print_found(&found, as_json);
    }
    if let Some(name) = &args.variants {
        return print_variants(&catalog::variants(kind, name, &Resources::read()).await?, as_json);
    }
    let (provider, base_url) = (args.provider.as_str(), args.base_url.as_deref());
    if let Some(model) = &args.test {
        let runtime = ProviderConfig::resolve(provider, base_url)?.connect(None)?;
        let started = std::time::Instant::now();
        let reply = llm::test_model(runtime.as_ref(), model).await?;
        let seconds = started.elapsed().as_secs_f64();
        // Asked the way a run asks before its first frame.
        let blind = can_see(runtime.as_ref(), model).await.err().map(|e| error_chain(&e));
        if as_json {
            let (sees, why_not) = (blind.is_none(), &blind);
            println!(
                "{}",
                json!({ "model": model, "seconds": seconds, "reply": reply.value, "sees": sees, "why_not": why_not })
            );
        } else {
            println!("{model} answered in {seconds:.1} s: {}", reply.value);
            match &blind {
                None => println!("Reads pictures"),
                Some(why) => println!("Doesn't read pictures: {why}"),
            }
        }
        return Ok(());
    }
    let place = match kind {
        Kind::Language | Kind::Vision => {
            Place::Runtime { provider: provider.into(), base_url: base_url.map(Into::into) }
        }
        Kind::Speech => Place::SpeechFolder,
    };
    if let Some(id) = &args.install {
        let terminal = std::io::stderr().is_terminal() && !as_json;
        let progress = move |p: InstallProgress| {
            if terminal {
                let part = match (p.completed, p.total) {
                    (Some(done), Some(total)) if total > 0 => format!(" {:.0}%", done as f64 * 100.0 / total as f64),
                    _ => String::new(),
                };
                eprint!("\r{:<72}", format!("{}{part}", p.status));
            }
        };
        catalog::install(&place, id, settings, &progress, &cancel_on_ctrl_c()).await?;
        if terminal {
            eprintln!();
        }
        if as_json {
            println!("{}", json!({ "installed": id }));
        } else {
            println!("Installed {id}");
        }
        return Ok(());
    }
    if let Some(id) = &args.delete {
        let was_there = catalog::delete(&place, id, settings).await?;
        update_settings(settings_id, |s| s.forget(&place, id))?;
        if as_json {
            println!("{}", json!({ "deleted": id, "was_there": was_there }));
        } else if was_there {
            println!("Deleted {id}");
        } else {
            println!("{id} wasn't there");
        }
        return Ok(());
    }
    let held = catalog::held(&place, kind, settings).await?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&held)?);
        return Ok(());
    }
    for h in &held {
        let mark = if h.offered { "*" } else { " " };
        let size = h.size.map(size_text).unwrap_or_default();
        let first_use = if h.downloaded { "" } else { "; downloads on first use" };
        // What it can do besides writing text, as the runtime says.
        let can = h.can.as_deref().filter(|c| !c.is_empty()).map(|c| c.join(", "));
        let about: Vec<&str> = [Some(h.about.as_str()), can.as_deref()].into_iter().flatten().collect();
        println!("{mark} {:<56} {size:>8}  {}{first_use}", h.id, about.join(" · "));
    }
    match place {
        Place::SpeechFolder => println!("* offered in the app's Setup; folder {}", settings.speech.dir().display()),
        Place::Runtime { .. } => {
            println!("* offered in the app's Setup as a {} model", format!("{kind:?}").to_lowercase())
        }
    }
    Ok(())
}

fn size_text(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1} GB", bytes as f64 / 1e9)
    } else {
        format!("{:.0} MB", bytes as f64 / 1e6)
    }
}

fn fit_words(fit: &Fit) -> &'static str {
    match fit {
        Fit::Gpu => "fits the GPU",
        Fit::Split { .. } => "partly from RAM (slower)",
        Fit::TooBig { .. } => "too big for this PC",
    }
}

/// Variants (installable models) as a table, or JSON.
fn print_variants(list: &[Variant], as_json: bool) -> anyhow::Result<()> {
    if as_json {
        println!("{}", serde_json::to_string_pretty(list)?);
        return Ok(());
    }
    for v in list {
        let marks: Vec<&str> =
            [v.best.then_some("best fit"), v.tested.then_some("tested"), (!v.installable).then_some("not installable")]
                .into_iter()
                .flatten()
                .collect();
        let (parameters, quantization) =
            (v.parameters.as_deref().unwrap_or(""), v.quantization.as_deref().unwrap_or(""));
        // What it can do besides writing text, then what it suits or how it answers.
        let can = v.can.as_deref().filter(|c| !c.is_empty()).map(|c| c.join(", "));
        let about: Vec<&str> = [can.as_deref(), v.note.as_deref()].into_iter().flatten().collect();
        println!(
            "{:<46} {:>8} {parameters:>6} {quantization:<11} {:<25} {:<16} {}",
            v.id,
            size_text(v.size),
            fit_words(&v.fit),
            marks.join(", "),
            about.join(" · ")
        );
    }
    Ok(())
}

/// What a search found, as a table, or JSON.
fn print_found(found: &[Found], as_json: bool) -> anyhow::Result<()> {
    if as_json {
        println!("{}", serde_json::to_string_pretty(found)?);
        return Ok(());
    }
    if found.is_empty() {
        println!("Nothing found.");
        return Ok(());
    }
    for f in found {
        let downloads = f.downloads.map(|d| format!("{d} downloads")).unwrap_or_default();
        let uploader = if f.trusted { "" } else { "other uploader" };
        let capabilities = (!f.capabilities.is_empty()).then(|| f.capabilities.join(", "));
        let about: Vec<&str> =
            [f.parameters.as_deref(), capabilities.as_deref(), f.note.as_deref()].into_iter().flatten().collect();
        println!("{:<48} {:<14} {downloads:>18} {uploader:<14} {}", f.name, f.source.site(), about.join(" · "));
    }
    println!("Open one: --variants NAME; install a variant: --install ID.");
    Ok(())
}

/// Changes the settings in use (or `--settings`'s; one given as a file is left alone) with `change`.
fn update_settings(settings_id: Option<&str>, change: impl FnOnce(&mut Settings) -> bool) -> anyhow::Result<()> {
    let data = store::data_dir();
    let id = settings_id.map_or_else(|| settings::active_id(&data), str::to_string);
    Ok(settings::update(&data, &id, change)?)
}

/// `settings`: the list and which one is in use, one as TOML, or picking the one in use.
fn settings_cmd(show: Option<String>, pick: Option<String>, as_json: bool) -> anyhow::Result<()> {
    let data = store::data_dir();
    let dir = data.join(Settings::FOLDER);
    if let Some(id) = pick {
        settings::set_active(&data, &id)?;
        if as_json {
            println!("{}", json!({ "in_use": id }));
        } else {
            println!("Settings in use: {id}");
        }
    } else if let Some(id) = show {
        let s = store::resolve::<Settings>(&id, &dir)?;
        if as_json {
            println!("{}", serde_json::to_string_pretty(&s)?);
        } else {
            print!("{}", s.write()?);
        }
    } else {
        let list = store::list::<Settings>(&dir);
        let in_use = settings::active_id(&data);
        if as_json {
            let all = json!({ "folder": dir, "in_use": in_use, "settings": list.profiles, "problems": list.problems });
            println!("{}", serde_json::to_string_pretty(&all)?);
        } else {
            for e in &list.profiles {
                let mark = if e.id == in_use { "*" } else { " " };
                let models: Vec<String> = e.profile.models.iter().map(|m| m.model.to_string()).collect();
                let models = if models.is_empty() { "no language models".into() } else { models.join(", ") };
                println!("{mark} {:<16} {} ({models})", e.id, e.profile.name);
            }
            for p in &list.problems {
                eprintln!("couldn't read {p}");
            }
            println!("Your settings: {} (* in use)", dir.display());
        }
    }
    Ok(())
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
    // Started as a speech worker: serve the job and go; otherwise transcription runs in workers.
    if let Some(code) = vodstudio_core::speech::worker::host() {
        return ExitCode::from(code as u8);
    }
    let cli = Cli::parse();
    VERBOSE.store(cli.verbose, Ordering::Relaxed);
    match run(cli.cmd, cli.json, cli.settings).await {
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

async fn run(cmd: Cmd, as_json: bool, settings_id: Option<String>) -> anyhow::Result<()> {
    // The settings profile `--settings` names, else the one in use.
    let settings = || -> anyhow::Result<Settings> {
        let data = store::data_dir();
        Ok(match settings_id.as_deref() {
            Some(id) => store::resolve(id, &data.join(Settings::FOLDER))?,
            None => settings::active(&data),
        })
    };
    match cmd {
        Cmd::Profiles { prompt, show } => profiles(prompt, show, as_json)?,
        Cmd::Settings { show, pick } => settings_cmd(show, pick, as_json)?,
        Cmd::Speech { download, delete } => {
            eprintln!("`vodstudio speech` is now `vodstudio models --kind speech` (--install, --delete).");
            let models = ModelsArgs {
                kind: KindArg::Speech,
                provider: "ollama".into(),
                base_url: None,
                suggested: false,
                search: None,
                source: None,
                variants: None,
                install: download,
                delete,
                test: None,
            };
            models_cmd(models, &settings()?, settings_id.as_deref(), as_json).await?
        }
        Cmd::Key { action, provider, base_url } => key(action, &provider, base_url.as_deref(), as_json)?,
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
        Cmd::Models { kind, provider, base_url, suggested, search, source, variants, install, delete, test } => {
            let models =
                ModelsArgs { kind, provider, base_url, suggested, search, source, variants, install, delete, test };
            models_cmd(models, &settings()?, settings_id.as_deref(), as_json).await?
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
            let opts = RunOptions { work_dir: work, cancel: cancel_on_ctrl_c(), ..RunOptions::default() };
            let mut request = request_for(vod, Profile::default(), &settings()?);
            speech.apply(&mut request)?;
            let p = vodstudio_core::pipeline::prepare(&request, &opts, &progress_events()).await?;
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
            let (mut request, opts) = request_from(vod, select, out, &settings()?)?;
            override_outputs(&mut request.profile.outputs, montage, bumper, gap)?;
            let (summary, _) = run_pipeline(request, opts).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                print_summary(&summary);
                for p in &summary.outputs {
                    println!("  {}", p.display());
                }
            }
        }
        Cmd::Prepare { vod, name, transcript, work, speech } => {
            let opts = RunOptions { work_dir: work, cancel: cancel_on_ctrl_c(), ..RunOptions::default() };
            let mut request =
                RunRequest { job_name: name, transcript, ..request_for(vod, Profile::default(), &settings()?) };
            speech.apply(&mut request)?;
            let p = vodstudio_core::pipeline::prepare(&request, &opts, &progress_events()).await?;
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
        Cmd::Check { request } => {
            let mut request = read_request(&request)?;
            settings()?.apply(&mut request);
            let problems = request.problems();
            if as_json {
                println!("{}", json!({ "problems": problems }));
            } else if problems.is_empty() {
                println!("No problems: it can run.");
            } else {
                problems.iter().for_each(|p| println!("{p}"));
            }
        }
        Cmd::Job { request } => {
            let mut request = read_request(&request)?;
            settings()?.apply(&mut request);
            let (summary, _) = run_request(request, progress_events(), cancel_on_ctrl_c()).await?;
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
            let (mut request, opts) = request_from(vod, select, None, &settings()?)?;
            // Moments only: printed here and kept in the job file.
            request.profile.outputs.clear();
            let (summary, moments) = run_pipeline(request, opts).await?;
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

/// Runs the pipeline with progress on stderr (when it's a terminal).
async fn run_pipeline(request: RunRequest, opts: RunOptions) -> anyhow::Result<(RunSummary, Vec<Moment>)> {
    let provider = request.provider()?.connect(None)?;
    Ok(vodstudio_core::pipeline::run(&request, provider.as_ref(), &opts, progress_events()).await?)
}

/// On stderr (stdout stays clean for --json): warnings always; stage names, notes and progress when it's a
/// terminal; with `--verbose`, every record, terminal or not.
fn progress_events() -> Events {
    let (tty, verbose) = (std::io::stderr().is_terminal(), VERBOSE.load(Ordering::Relaxed));
    let clear = if tty { "\r\x1b[K" } else { "" };
    Arc::new(move |e| match e {
        JobEvent::Record(r) => match r.kind {
            _ if verbose => eprintln!("{clear}{}", r.text()),
            RecordKind::Warning => eprintln!("{clear}{}", r.text()),
            RecordKind::Start if tty => {
                if let Some(stage) = r.stage {
                    eprintln!("{stage:?}...")
                }
            }
            RecordKind::Note if tty => eprintln!("{clear}{}", r.message),
            RecordKind::Done if tty => eprint!("{clear}"),
            _ => {}
        },
        JobEvent::Progress { stage, fraction, detail } if tty => {
            eprint!("{clear}{stage:?} {:>3.0}% {}", fraction * 100.0, detail.unwrap_or_default())
        }
        JobEvent::Progress { .. } | JobEvent::Heard { .. } => {}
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
    for sense in &s.lost {
        println!("{}", sense.notice());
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
