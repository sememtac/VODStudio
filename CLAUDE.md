# VODStudio

Rust app that finds interesting moments in stream VODs with local or frontier models and outputs montage /
selects timelines, clips, text lists and transcripts. Design and decisions: `docs/ARCHITECTURE.md` (read it before
changing structure; record new decisions there). Public, MIT-licensed open-source project.

## Rules
- Standalone product: no references to any particular streamer, guild, game community or personal video project,
  in code, presets, docs, tests or commit messages. Test media lives outside the repo; point tests at it with the
  `VODSTUDIO_TEST_MEDIA` environment variable and skip when it's unset.
- Public repo: nothing about a contributor's machine (paths, drives, hardware, installed tools) goes in tracked
  files. Machine notes belong in `CLAUDE.local.md` (gitignored).
- Never commit media or model files (VODs are multi-GB; `.gitignore` blocks the usual extensions). Check
  `git status` before every commit.
- The engine (`vodstudio-core`) stays headless. The app, CLI and API are thin layers; every feature must be
  reachable from the CLI with `--json` (agents use it).
- Selection output is grounded: a model's quote must be found in the transcript, and times come from word timings,
  never from the model.
- API keys live in the OS keychain, never in files. The HTTP API binds loopback only until it has auth.
- Don't launch the desktop app or drive any GUI from an agent session; the developer runs it.
- Local models: check free VRAM and RAM before loading one. Ollama ignores a blank `CUDA_VISIBLE_DEVICES`; use
  `-1` (and `OLLAMA_VULKAN=0`) to force CPU.

## Build and test
- `cargo test`, `cargo clippy --all-targets -- -D warnings`, `cargo fmt --all` (max width 120) before committing.
- Default members skip the Tauri app; build it with `cargo build -p vodstudio-app`.
- Types the UI receives derive `ts_rs::TS` with `#[ts(export)]`. `cargo test` (and `cargo test -p vodstudio-app`
  for the app's own types) regenerates `app/ui/src/lib/bindings/`; commit them with the Rust change. Don't declare
  those types by hand in TypeScript.
