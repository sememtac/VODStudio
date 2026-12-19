//! `vodstudio`: the engine from a terminal, a script or an agent. With `--json`, every command prints one JSON
//! value on stdout (errors as `{"error": "..."}`), so agents never have to parse prose.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::Context;
use clap::{Parser, Subcommand, ValueEnum};
use serde_json::json;
use vodstudio_core::criteria::Criteria;
use vodstudio_core::llm::{ProviderConfig, ProviderKind};
use vodstudio_core::media::MediaTools;
use vodstudio_core::transcript::{Transcript, TranscriptFormat};

#[derive(Parser)]
#[command(name = "vodstudio", version, about = "Find the best moments in your VODs")]
struct Cli {
    /// Print machine-readable JSON (for scripts and agents).
    #[arg(long, global = true)]
    json: bool,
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
    /// Transcribe a VOD (not implemented yet).
    Transcribe { vod: PathBuf },
    /// Find moments in a VOD (not implemented yet).
    Select {
        vod: PathBuf,
        #[arg(long, default_value = "default")]
        preset: String,
        /// provider/model, e.g. ollama/qwen3.5:9b
        #[arg(long)]
        model: Option<String>,
    },
    /// Run the local API for agents and scripts (loopback only).
    Serve {
        #[arg(long, default_value = "127.0.0.1:7878")]
        addr: SocketAddr,
    },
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

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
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
            let provider = provider_config(&provider, base_url)?.connect(None)?;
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
        Cmd::Transcribe { .. } => return Err(vodstudio_core::Error::NotImplemented("transcribe").into()),
        Cmd::Select { .. } => return Err(vodstudio_core::Error::NotImplemented("select").into()),
        Cmd::Serve { addr } => vodstudio_server::serve(addr).await?,
    }
    Ok(())
}

/// A built-in provider by id, or an OpenAI-compatible server at `base_url`.
fn provider_config(id: &str, base_url: Option<String>) -> anyhow::Result<ProviderConfig> {
    let builtin = ProviderConfig::builtin(id);
    Ok(match (builtin, base_url) {
        (Some(cfg), None) => cfg,
        (Some(cfg), Some(url)) => ProviderConfig { base_url: url, ..cfg },
        (None, Some(url)) => ProviderConfig {
            name: id.into(),
            kind: ProviderKind::OpenAiCompatible,
            base_url: url,
            keychain_entry: None,
        },
        (None, None) => anyhow::bail!("unknown provider {id:?}: use ollama, lmstudio or llamacpp, or give --base-url"),
    })
}
