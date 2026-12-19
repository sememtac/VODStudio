# VODStudio

Find the best moments in your stream VODs, locally or with frontier models, and get them out as a montage, a
selects timeline, rendered clips, or a plain list.

**Status: pre-alpha.** The workspace, core types, criteria presets, transcript export, CLI and local API skeleton
exist; transcription, selection and timeline export are next. Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Planned

- Point it at your VODs; pick what you want found (presets for funny / wholesome / hype, just funny, intense
  moments, or write your own criteria and prompt).
- Pick the model: any local model (Ollama, LM Studio, llama.cpp) or an API (Claude, OpenAI, Gemini, and other
  OpenAI-compatible hosts). Users with bigger GPUs can try bigger models.
- Choose the output: an automatic **montage** with bumpers between moments, a **selects** timeline, **clips**, or a
  **text** list of points of interest; export the full **transcript** (SRT, VTT, TXT, JSON).
- Timelines for DaVinci Resolve and Premiere Pro (FCP7 XML), plus EDL, FCPXML and OTIO.
- Agent-ready: `vodstudio --json ...` for every command, a local HTTP API, and an MCP server.

## Build

Needs Rust (stable, see `rust-toolchain.toml`) and ffmpeg on PATH for media work. The desktop app also needs
Tauri's platform prerequisites (https://v2.tauri.app/start/prerequisites/): MSVC build tools and WebView2 on
Windows, Xcode command line tools on macOS, WebKitGTK on Linux.

```
cargo test                        # engine, CLI, API
cargo run -p vodstudio-cli -- presets
cargo build -p vodstudio-app      # desktop app (Tauri v2; first build takes a while)
```

## Layout

```
crates/vodstudio-core     engine
crates/vodstudio-cli      `vodstudio` command line
crates/vodstudio-server   local HTTP API
app/                      desktop app (Tauri v2)
presets/                  built-in selection criteria
docs/                     design notes
```

## License

MIT, see [LICENSE](LICENSE).
