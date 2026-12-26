# VODStudio

Find the best moments in your stream VODs, locally or with frontier models, and get them out as a montage, a
selects timeline, rendered clips, or a plain list.

**Status: pre-alpha.** The headless pipeline runs from the command line: give it a VOD and a transcript, pick a
model (Ollama, or any OpenAI-compatible server), and it writes ranked moments, a selects and a montage timeline (FCP7
XML for DaVinci Resolve and Premiere Pro), a Markdown list and the transcript. Built-in transcription (whisper.cpp)
is in; the desktop app is next. Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```
vodstudio models                                  # installed Ollama models
vodstudio models --suggested                      # models to start with, and whether each fits this PC
vodstudio models --search deepseek                # Ollama's library, then Hugging Face (--source: one of them)
vodstudio models --kind vision --search ""        # vision models (--kind vision: also their list and Recommended)
vodstudio models --variants deepseek-r1           # its tags, each with size and fit (owner/repo: its quantizations)
vodstudio models --install qwen3.5:9b             # into Ollama (also hf.co/<repo>:<quant>); --delete removes one
vodstudio models --kind speech --search turbo     # the same for speech models (fine-tunes too: --source huggingface)
vodstudio run stream.mp4 --model ollama/qwen3.5:9b --language en      # transcribes first
vodstudio run stream.mp4 --model ollama/qwen3.5:9b --transcript stream.json --out D:/edits
vodstudio run stream.mp4 --model ollama/qwen3.5:9b --check --screen   # a second look at each pick, with the screen
vodstudio run game.mp4 --model ollama/qwen3.5:9b --lead shown         # moments from what is shown (or: said, both)
vodstudio eval stream/stream.vodstudio --reference my_picks.json --montage 5:00
```

Results go to a folder named after the job (`--name`, or the VOD's name; next to the VOD, or under `--out`): a job
file, `<job name>.vodstudio`, with
the settings, moments and log (the desktop app opens it), timelines in `Edit/`, the moment lists and transcript
files asked for in `Analysis/`, reusable intermediate files in `Work/`. Without `--transcript` it
transcribes with whisper.cpp (`--speech-model`, `--vocab "names, game terms"`); a given
transcript can be VODStudio's JSON or another recognizer's with word timings (faster-whisper / WhisperX style).
`--check` has the model look at each pick again on its own, knowing what was picked before it: picks the two looks
disagree on leave the montage and stay in the lists, for review. `--screen` adds what was on screen to that second
look: a model that reads pictures (`--vision-model`, else the language model itself; it may run elsewhere:
`--vision-base-url`) describes a few frames around each pick. `--lead` says which sense proposes the moments: `said`
(commentary, conversation; the default), `shown` (action, scoring: a model that reads pictures watches the whole
video, a frame every few seconds, which takes far longer) or `both`, read as one timeline. A run that loses its
hearing or its sight (no sound, a speech or vision model that fails) goes on with what it has and says what it lost;
with nothing heard, `--screen` has the picture watched and judged on its own. A deciding model that fails stops the
run. Frames go as pictures to the provider the vision model is in (Ollama, Claude, or an OpenAI-compatible server or
API); the video itself stays on the machine. `vodstudio models --test MODEL` says whether a model reads pictures.

## Planned

- Point it at your VODs; pick what you want found (profiles for funny / wholesome / hype, just funny, intense
  moments, or your own: criteria, prompt, model and outputs saved together).
- Pick the model: any local model (Ollama, LM Studio, llama.cpp) or an API (Claude, OpenAI, Gemini, and other
  OpenAI-compatible hosts). Users with bigger GPUs can try bigger models. API keys stay in the OS keychain
  (`vodstudio key set anthropic`, `vodstudio key set custom --base-url https://api.deepseek.com` for another
  server, or the app's key field), never in a file.
- Choose the output: an automatic **montage** with bumpers between moments, a **selects** timeline, or a **text**
  list of points of interest; export the full **transcript** (SRT, VTT, TXT, JSON).
- Timelines for DaVinci Resolve and Premiere Pro (FCP7 XML).
- Agent-ready: `vodstudio --json ...` for every command, a local HTTP API, and an MCP server.

## Build

Needs Rust (stable, see `rust-toolchain.toml`) and ffmpeg on PATH for media work.

- Transcription builds whisper.cpp: CMake, a C/C++ compiler and libclang (LLVM; set `LIBCLANG_PATH` to its `bin`
  folder if it isn't found). `--no-default-features` builds the CLI without it.
- `--features cuda` adds NVIDIA GPU transcription and needs the CUDA toolkit. On Windows, build it from a Visual Studio
  developer prompt with `CMAKE_GENERATOR=Ninja` (unless CUDA's Visual Studio integration is installed), and set
  `CMAKE_CUDA_ARCHITECTURES` to your GPU's compute capability (e.g. `86`) for a much shorter build.
- Speech models download on first use into `VODSTUDIO_MODELS` (default: the OS's local data folder) and are checked
  against their published SHA-256.
- The desktop app also needs Tauri's platform prerequisites (https://v2.tauri.app/start/prerequisites/): MSVC build
  tools and WebView2 on Windows, Xcode command line tools on macOS, WebKitGTK on Linux.
- API keys are kept in the OS keychain; on Linux that's the Secret Service, so building needs `libdbus-1-dev` and
  `pkg-config`. Without a Secret Service running, set the key in the environment instead (`ANTHROPIC_API_KEY`).

```
cargo test                        # engine, CLI, API
cargo run -p vodstudio-cli -- profiles
```

The desktop app's screens are Svelte + TypeScript; build them first (Node and pnpm), then the app:

```
cd app
pnpm install
pnpm build                        # screens -> app/ui/dist
cd ..
cargo build -p vodstudio-app      # target/debug/vodstudio-app (first build takes a while)
```

`pnpm dev:app` (in `app/`) runs it with live reload while working on the screens (`src-tauri/tauri.dev.conf.json`
adds the dev server; plain cargo builds always use the built screens). The app keeps its own data in
the OS's per-user app data folder, or in `VODSTUDIO_DATA_DIR` when that's set.

## Layout

```
crates/vodstudio-core     engine
crates/vodstudio-cli      `vodstudio` command line
crates/vodstudio-server   local HTTP API
app/                      desktop app (Tauri v2 in src-tauri, Svelte screens in ui)
profiles/                 the profiles VODStudio ships (TOML)
docs/                     design notes
```

## License

MIT, see [LICENSE](LICENSE).
