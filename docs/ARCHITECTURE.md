# VODStudio architecture

VODStudio finds the interesting moments in long stream recordings (VODs) and hands them to the user at the level
of automation they want: a finished montage timeline, a selects timeline to pick from, or a plain list of points of
interest. It runs fully local (local speech recognition, local language models) or with frontier models through
their APIs, and every feature is reachable by agents.

Audience: people who stream a lot and edit their VODs into highlights, at every skill level. The default path is
a few clicks; everything behind it (criteria, prompt, model, strategy, cut rules) is editable.

## Decisions

| Topic | Decision | Why |
|---|---|---|
| Language | Rust, Cargo workspace | user requirement; one engine for app, CLI and API |
| Desktop UI | Tauri v2 shell over the Rust engine | in-app video preview needs an HTML5 `<video>` element, which native Rust UI kits can't give cheaply; WebView2 / WKWebView / WebKitGTK are on every target OS |
| UI frontend framework | TypeScript + Svelte 5, built with Vite (`app/package.json`, sources in `app/ui`) | fastest path to a polished, approachable UI; typed calls into the engine; the alternative was Leptos (all-Rust, WASM) |
| License | MIT | public open-source project |
| Speech recognition | whisper.cpp through `whisper-rs`, behind the `Transcriber` trait; cargo feature `whisper` (default in the CLI), `cuda` for NVIDIA | GPU on NVIDIA (CUDA), AMD/Intel (Vulkan) and Apple (Metal); word timestamps; no Python |
| Speech models | official ggml files (whisper.cpp and Silero VAD repositories on Hugging Face) with pinned sizes and SHA-256, downloaded on first use into `VODSTUDIO_MODELS` or the OS's local data folder, verified while streaming; fine-tunes from Hugging Face by repository and file, verified against the repository's SHA-256, their words timed by the top two decoder layers | no bundled weights; tamper and truncation checks; users on small system drives can move the folder; a fine-tune's alignment heads aren't known, and the top layers measured closest to them (see Models) |
| Speech process | transcription runs in a worker process: the host (CLI or app) starts its own executable again with `--speech-worker` (same build: same GPU support), sends the job on stdin and reads reports on stdout, one JSON object a line, the transcript last; Cancel ends the worker, and a worker whose host is gone (closed mid-run) stops at its next report; tests run it in-process | all the memory transcription takes (the model, whisper.cpp's state, on the GPU the CUDA driver's share) goes back when the worker exits; whisper.cpp aborts its process on a CUDA error or when alignment outgrows its memory, which ends the worker, not VODStudio |
| Local models | Ollama native API first; LM Studio, llama.cpp server, vLLM through the OpenAI-compatible adapter | Ollama lists installed models (free model picker) and handles GPU offload |
| Frontier models | adapters: `openai_compatible` (OpenAI, Gemini's compatibility endpoint, other hosts that speak it: DeepSeek, Zhipu GLM, OpenRouter, Mistral, a vLLM server, each by its address, typed with or without its scheme: `https://` for the internet, `http://` for this machine and a local network), `anthropic` (Messages API over HTTP: no official Rust SDK); built-in providers `anthropic`, `openai`, `gemini`; keys in the OS keychain (`keyring`). Replies are held to the schema (`json_schema`); a server that turns that down with 400 or 422 (DeepSeek and Zhipu take only `json_object`) is asked again for a JSON object with the schema in the prompt, and that way from then on once it answers (the engine checks every reply) | covers Claude, OpenAI, Gemini and most other hosted models; new providers are one adapter |
| Subscriptions | through the agent API, not through VODStudio | a subscription (Claude Max, ChatGPT, ...) belongs to the user's own agent (Claude Code, Codex CLI, Gemini CLI); the agent drives VODStudio over MCP/CLI, VODStudio never holds those credentials |
| API keys | OS keychain (`keyring`), never in settings files: a known API's under its id, another server's under its address (`server:api.deepseek.com`), so each keeps its own; a server on this machine takes none | |
| Models | one catalog for both kinds (see Models): installed, recommended, search, variants, install, delete, offered in Setup; language models install into Ollama (its library by tag, Hugging Face GGUF repositories); speech models are whisper.cpp files checked against their SHA-256; search uses Hugging Face's API first, Ollama's library page second (it has no API) | trying a model, and deleting one that doesn't suit, happen in one place and the same way for both kinds; a curated list goes stale, a search doesn't |
| Settings | settings profiles (`settings::Settings`, TOML in `<data folder>/settings/`), apart from job profiles: the language models set up on this machine (each with its address), the speech models folder, GPU use; a job profile names which models a job uses, and settings fill in the rest as its request is built | a profile shared between machines carries no server or folder that only one of them has; Setup picks models instead of configuring them |
| Media | ffmpeg / ffprobe as external tools | probing, audio extraction and single frames (for a model that reads pictures); bundling vs requiring it is open |
| Editor interchange | FCP7 XML (xmeml) | DaVinci Resolve and Premiere Pro import it; other formats are on the roadmap |

## Output tiers

From fully automatic to fully manual; a run can produce any combination (`OutputRequest`):

1. **Montage**: the top highlights by rank until moments plus bumpers reach a target airtime (the last one may run
   over), played in stream order, a bumper between moments. Import and publish, or polish. No highlights, no
   montage (the run says so).
2. **Selects**: every ranked moment on one timeline, rank order (highlights first), a short gap between moments,
   markers with rank, title and quote (highlights starred when moments for review are there too). The user builds
   the edit from it.
3. **Text**: a Markdown / CSV / JSON list of points of interest (time, length, category, title, quote; highlights
   and moments for review in separate tables in Markdown, a `highlight` column in CSV).
5. **Transcript**: SRT, VTT, TXT or JSON, independent of selection.

Timelines never contain pre-cut media: every clip references the original VOD with in/out points, so the editor can
extend any cut. FCP7 XML specifics (what Resolve and Premiere accept): xmeml v4, the sequence at the VOD's frame rate
(integer timebase plus the NTSC flag for 1001-denominator rates), one video track and an audio track per source
channel (up to two), the video and audio clip items of each cut linked, each file described once and referenced by
id afterwards, `file://localhost/` URLs with the drive colon percent-encoded, markers on the sequence.

Each job gets an output folder named after it (`RunRequest::job_name`; the VOD's name unless the user names the
job), next to the VOD unless the user picks a base folder:

```
<job name>/
  <job name>.vodstudio   the job file: settings, results and every run's log; VODStudio opens it
  Edit/       <job name>_montage.xml, <job name>_selects.xml    timelines to import
  Analysis/   moments.md / .csv / .json, transcript.srt / ...   the lists and transcript files asked for
  Work/       probe, audio, envelope, transcript, model verdicts, run.log: reused by the next run, safe to delete
```

The job file (`jobfile::JobFile`, JSON) is the one file to reopen a VOD's results from, so users open a file rather
than a folder, and the log is read in the app rather than in a text editor (which can export it). It holds the latest
finished run's `RunSummary`, with its settings as a `RunRequest` so a run can be repeated exactly, its moments, and
every run's log records, oldest first: the settings, each stage's start, details and time, every window's verdict
with its time and tokens, the quotes that couldn't be found in the transcript, the files written, and why a run
stopped. Whole transcripts and prompts stay out of it. It's written whole through a temporary file at the end of a
run, finished or not; each record also goes to `Work/run.log` as a line of text when it's written (it survives a
crash) and to the run's listener (`JobEvent::Record`: the app's steps, notes and live log). Output folders from
before job files (`Analysis/run.json`, `moments.json`) still open.

A run's history is one stream of `logging::LogRecord { at, stage, kind, message, data }`. `at` is UTC seconds to
the millisecond (so JSON gives it back exactly); `stage` is none for the run as a whole; `kind` is `start`, `detail`
(for the log, and the app's step it belongs to), `note` (for the user), `warning` (something failed and the run
went on, or it was cancelled), `error` (why it stopped) or `done`. A run starts with a `start` record without a
stage and, when it finishes, ends with a `done` one. `data` holds the facts behind a message for tools (the run's
settings). Progress and recognized lines are live only (`JobEvent::Progress`, `Heard`): they change too often to
keep. The text form (`[stage] warning: message`, stamped with the UTC time and the seconds since the run started)
is what `run.log` and "Export log" contain; `logging::from_text` reads it back, which is how version-1 job files'
text logs become records.

A run can cover part of a VOD (`RunRequest::segment`, VOD time). Unless the job is named, it gets its own folder,
`<VOD name> 1h00m00s-1h30m00s/`, with its own job file, timelines and `Work/`, so it never overwrites a run of the
whole VOD or of another part. Only that part is extracted and transcribed (the audio's times are offset into VOD time; a transcript
of the whole VOD from an earlier run is cut to it instead), the envelope and loudness carry the segment's start, and
cuts stay inside the segment.

A job's name is made safe for file names (`safe_name`: characters Windows doesn't allow become spaces; a name with
nothing left falls back to the VOD's). A named job's folder starts without a transcript, so, like a segment, it
reuses the one in the VOD's own folder when that was made with its speech settings.

## Pipeline

`Probe -> ExtractAudio -> Transcribe -> Signals -> Select -> Ground -> Rank -> Trim -> Export` (`pipeline::Stage`).
Each stage writes its artifacts to the output folder's `Work/` (`probe.json`, `transcript.json`, `audio.wav`,
`envelope.f32`, the judge's log, `moments.json`), so jobs resume after a crash or cancel, and the agent API can run a
single stage (`prepare` runs everything that needs no model). A run can be cancelled: ffmpeg, the model download,
whisper and the judge stop at their next safe point (a progress line, a download chunk, a speech chunk, a model
call) and what's finished stays in `Work/`. Runs report stage starts and ends, progress with a short detail
("window 37 of 233"), notes for the user, details of what a stage just did (a speech chunk recognized, a window
judged; these also go to the log), recognized lines (`Heard`, shown live, not logged) and the log's lines (`Log`).
After selection the engine
asks the model's runtime to unload the model (Ollama: `keep_alive: 0`) if it was used, and a vision model of its
own if frames were shown to it, so their memory is free for the editor; `LlmProvider::loaded` lists what a runtime
holds in memory.

- **Transcribe**: 16 kHz mono audio, VAD, word timestamps. The user's context (streamer and friends' names, game
  terms) becomes recognizer vocabulary. Recognizers hallucinate names in silence: filter repeated vocabulary-only
  lines, and re-check lines that contain names without vocabulary biasing before trusting them. The stages
  (`speech/`): `audio` plans the chunks and measures loudness per 10 s in one pass over the WAV, then reads each chunk
  on its own (a 4-hour VOD holds one 10-minute chunk, 38 MB, not 0.9 GB); `language`; `cleanup` (each filter returns
  why it dropped a line, and every chunk's record counts the drops per filter in its `data`); the stage loop in
  `speech/mod.rs` over an `Engine` (whisper.cpp in `speech/whisper.rs`; another recognizer plugs in there). It all
  runs in a worker process (`speech::worker`, a `Transcriber` that starts the host's executable with
  `--speech-worker`): the job goes in on stdin, and progress, lines, the language and each chunk's record come back on
  stdout, then the transcript; a worker that ends without one is an error with what it wrote to stderr. VODStudio's
  memory counts its workers' (`resources::vodstudio_memory_mb`): on a 10-minute clip (CPU, small-q5_1) transcription
  peaked at 840 MB, as it did in-process, and VODStudio held 3 MB once the worker had ended; a worker's transcript is
  the one an in-process run gives (`transcribes_in_a_worker_and_gives_everything_back`). whisper.cpp runs on 10-minute
  chunks cut at the quietest 10 ms within 10 s of each mark (steady progress), with nothing carried over between
  chunks, beam search (5; on stream audio greedy decoding dropped a quarter of the words), and word times from the
  model's cross-attention (DTW) where whisper.cpp knows its alignment heads. Within a chunk whisper.cpp feeds each
  30-s window the text of the windows before it: that keeps more of the speech (without it, large-v3-turbo missed
  about 70 s of talk in a 10-minute test), but one bad window can repeat through the rest of the chunk (medium-q5_0
  wrote "." for every window of a chunk that opened on intro music). A chunk whose lines are half or more dropped as
  noise or invented (at least 5) is therefore recognized again with each window on its own, and lines of punctuation
  alone are dropped. Voice activity detection (whisper.cpp's Silero, on one thread: about 0.2% of real time; more
  threads only add synchronization) finds the speech in each chunk: a chunk with under a second of it is skipped, and
  a line with no detected speech under it or within 2.5 s is dropped. whisper writes "you" and "thank you" every 30 s
  over silence and music; short real lines over game audio sit just outside the detected spans, so nearness decides,
  not overlap. A stretch of 10 s or more between lines that holds 3 s or more of detected speech (the detector finds
  speech in bursts) is recognized again on its own, with 5 s of audio either side, and the words heard inside the
  stretch fill it (the chunk's record counts them). That second listen runs on a decoder state of its own: whisper.cpp
  keeps the random state of the sampling it falls back to on hard audio in the decoder state, and sharing it changed
  the text of every later chunk. The vocabulary is the initial prompt, which whisper.cpp applies to a chunk's first
  window only (its `carry_initial_prompt` isn't exposed by `whisper-rs` yet). The language, unless the user gives one,
  is detected once for the whole VOD: whisper's language probabilities on the 5 loudest 30-s stretches at least a
  fifth of the audio (at most 5 minutes) apart, summed; every chunk is then recognized in it. Left to itself,
  whisper.cpp detects the language per chunk from the chunk's first 30 s, and a chunk that opens on music or silence
  came out as invented text in another language. Clean-up: runs of more than 4 identical words collapse to 3 plus
  `[xN]`, and a phrase of 2-6 words said 3+ times in a row to one saying plus `[xN]`; a segment is dropped when 4+
  words are 80% vocabulary (plus "thank you") with 2+ different names, when a loop covers 10+ words, or when it's
  quiet (no-speech probability > 0.6) and unsure (mean token log-probability < -0.8). The re-check without vocabulary
  is not built yet. On an 8 GB GPU (CUDA build), large-v3-turbo recognizes two minutes in about 4 s (a 4-hour VOD in
  about 10 minutes), word ends within 0.17 s of a reference transcript 90% of the time; the small model on CPU is
  several times slower. Both agree with that reference (itself from a small model) to a similar degree, which says
  nothing about which is more accurate. On CUDA the small model emitted fewer, longer segments with a quarter fewer
  words than on CPU, so GPU builds default to large-v3-turbo, for speed rather than for proven accuracy. Progress
  within a chunk comes from whisper.cpp's progress callback; its new-segment callback is unreliable with DTW timing,
  so lines are reported per chunk. `whisper-rs` 0.16's safe abort-callback wrapper casts the closure to the wrong type
  (it aborts at once) and its safe progress wrapper leaks a boxed closure per call, so both callbacks are set through
  the raw API.
- **Signals**: a 10 ms voice-band envelope (300-3400 Hz, 4th-order Butterworth high- and low-pass) used to snap
  cuts into gaps between words, and loudness every 0.5 s as a robust z against the rolling one-minute median, smoothed
  over 2 s, zero in and within 30 s of muted stretches (the baseline is wrong there). A line at z >= 2.5 is shown to
  the model as loud (`!`). Signals inform ranking only as much as the criteria ask (`SignalWeights`).
- **Select**: a model judges the transcript against the criteria (`SelectionStrategy`):
  - `WindowJudge` (default): short overlapping windows (2 min, 1 min hop), the two best moments of each, each
    scored on its own (`picks_per_window`; one a window lost a moment whenever a window held two: fold 25).
    Small prompts, works with small local models, tight cuts. One context size per run, from its longest prompt
    (Ollama reloads the model whenever `num_ctx` changes). Verdicts go to a log named after the model and a
    fingerprint of the prompt and settings, so a stopped run resumes and other settings never reuse it; a window
    whose reply stays invalid after one retry is logged and tried again on the next run. Schema property order is
    generation order: the score first, the payoff line last.
  - `ChunkReader`: long chunks (an hour of transcript, ~8k tokens) returning a shortlist (`shortlist`, default 15);
    for large-context models. The same judge reads the chunks (`Reads::Chunk`), so grounding, ranking, trimming and
    the resumable log are shared; picks from overlapping chunks go through the same merging (not yet tested across
    chunks). Not offered in the app until fold 8 has measured it (profiles and the CLI can use it).
  - A second look (`Profile::check`, optional): after grounding and before ranking, each candidate is judged again
    on its own with the lines around it and the moments agreed on before it, and stays a highlight only when both
    looks agree; the others are kept for review with the reason (see fold 16 for the rule and what it measured).
    With `check.screen` the second look also reads what was on screen around the line: a model that reads pictures
    (`Profile::vision`, else the language model) describes a few frames, and its lines are read with the
    transcript (fold 17).
- **Ground**: the model's payoff line must be found in the words of the segments it was shown; its time comes from the
  word timings, never from the model. Line times copied with it (`[0:23:48]`, as the window shows lines) go, then the
  line is split at ` / ` and `...`; pieces of 3+ words must reach a similarity of 0.6 (2 x common words in order /
  total words, case and punctuation ignored), shorter quotes must match exactly. Equally good matches go to the one
  nearest the model's timestamp, which is only a tie-breaker. Ungrounded picks are dropped. The setup line the judge
  names is looked up by its stamp among the window's lines before the payoff (`Pick::setup_at`: that line's start, the
  transcript's time; a stamp that matches no line names none). Titles lose a leading article ("The Impossible Split"
  becomes "Impossible Split").
- **Rank**: drop picks that miss the minimum score (3 by default; a pick's score is its expected score where the
  provider gives probabilities, rounded for the cut, else the digit the model printed) or are in category `none`;
  order highlights first, then by that score, then
  loudness z around the payoff times its weight, then stream position; drop any pick whose payoff is within 25 s of a better one (windows
  overlap); then, among picks with the same score and whole-number signal, take categories in turn (best of each
  first). Ranking is its own stage because it decides what reaches a montage.
- **Trim**: out = 0.3 s after the quote's last word; in = 6 s before its first word, or the start of the setup line
  when that is earlier; as long as the criteria allow (their shortest and longest moment, the range the model is told;
  a long setup or quote loses its beginning). The in point moves to the quietest 10 ms from 0.25 s before to 0.05 s
  after it, the out point from 0.05 s before to 0.25 s after (so neither cuts into a word), then both are quantised to
  the VOD's frame rate. One piece a moment: a setup minutes before its payoff (a callback) is held to the longest
  moment, not cut as a second piece.

### What early testing showed (and the design takes from it)

On a 4-hour multiplayer stream, scored against the 20 moments a human editor actually published (picked from a
frontier model's shortlist, so the comparison favours frontier models' taste; one stream, small sample):

- A frontier model reading hour-long chunks with the default criteria found all of them. A 9B local model on an
  8 GB GPU, same criteria, found about half; a 4B model slightly fewer, five times faster. Switching the 9B model to
  short windows tightened the cuts (11 s median against 30-40 s) but did not raise the count.
- Loudness and laughter flags marked almost none of the published moments in conversational content: model quality
  sets the ceiling. Hence the model picker, the selects tier (weaker models need easy review), and loudness as a
  criteria-controlled weight (it does matter for "intense shouting" presets).
- With naive ranking (model score, then position) even the frontier model's 5-minute montage kept only 8 of 20
  published moments although it had found all 20: ranking is as important as finding.
- The local models' misses were comprehension, not search: a deadpan jinx line was read and scored 1 out of 5.
  Larger local models (30B-class mixture-of-experts with RAM offload) are the next thing to measure.
- Ollama's default context is small and truncates silently: the engine always sets the context size from the
  prompt. On a gaming PC, check free VRAM and RAM before loading a model and warn instead of paging the game out.
- First full run of this engine on the same stream (9B local model, window judge, the generic `default` preset
  with no stream-specific context): every pick grounded, 79 moments, cuts 8.5 s median; 11 of the 20 published
  moments found (10 at 70 picks, where the prototype's stream-specific judge found 10-12). But the model rated 48 of
  the 79 picks 5/5, so the 5-minute montage is decided by tie-breaks: it kept 2-3 of 20, and random tie-breaks
  give 0-6 (3.2 on average); loudness as the tie-break did no better. Scores from small models stop
  discriminating at the top, so ranking needs another signal (a comparative pass over the shortlist, a stricter
  scale, a larger model), not a different tie-break.
- The same model and preset with three sentences in `context` (the game, the streamer's and the regulars' names)
  found 16 of the 20 (at 70 picks, against 10) and kept 6 of 20 in the montage: for small models the user's notes
  about the stream mattered more than anything else tried, so setup asks for them.
- A 30B mixture-of-experts model of the previous generation (3B active; 6 of its 19 GB on the 8 GB GPU, the rest in
  RAM, about 30 minutes for the 4-hour stream) with the same notes found fewer (9-11 of 20, 5-6 in the montage).
  It rated more strictly (10 picks at 5/5 against 43) but piled the rest into 4/5, so ranking still had no signal.
  Model generation mattered more than size here, and loading it next to a desktop session pushed the system into
  paging (one failed load with other apps open), so the VRAM/RAM check before loading matters.
- A newer 26B mixture-of-experts model (4B active; 19 GB, two thirds of it in RAM beside an 8 GB GPU, about 1.5-2
  times the 9B's judging time plus minutes to load) against the 9B, both with two picks a window, on the three videos
  of the fourth refactor: the football broadcast's strong moments found went from 14 to 22 of 33, its touchdown labels
  from 5 right of 18 to 5 right of 6, and its overtime read as it happened (a field goal, a fumble ruled and reviewed,
  the tying and the winning kick) where the 9B had invented winners; the tournament game's from 6 to 7 of 7 with
  who-did-what right in the titles; the interview's stayed level (36 against 38 of 44, the same top 20). A newer 35B
  mixture-of-experts model of another family (3B active, 23 GB, the same speed) landed between the two: the
  broadcast's 17 of 33 with touchdown labels as good (5 right of 6) but its overtime partly invented again, the
  tournament game's 6 of 7, the interview's 34 of 44. The previous generation's 30B mixture-of-experts model did worse
  than the 9B: generation mattered more than size again, and the engine's mechanisms carried over to the bigger model
  unchanged.

## Evaluation

`vodstudio eval` scores moments against a reference for the same VOD (moments a person picked or published; a JSON
list of labelled spans, kept outside the repo). Lenient: one of a moment's cuts, widened by 5 s, overlaps a reference
span. Pointed: the moment's quote is within 15 s of a reference span (its grounded position, or found in the
transcript within 2 minutes of its cuts). Reported for all moments, the top 10/20/50 and the montage, so ranking is
measured as well as finding.

## Profiles, criteria and prompts

A profile (`profile::Profile`, a TOML file) is saved settings applied to any VOD: a name, the criteria, the model
and its address, speech settings (vocabulary included), the selection strategy, ranking, trim rules, outputs and
temperature. VODStudio ships `default` (funny, wholesome, hype), `funny` and `intense` (`profiles/*.toml`); the
user's are in `<VODSTUDIO_DATA_DIR or local data folder>/profiles`, one file each, named by id. A user file with a
shipped id holds the user's changes to it; deleting it brings the shipped one back. The app's Setup edits a profile
(save, save as new, discard, delete); the CLI takes `--profile <id or file>` with flags over it; `vodstudio
profiles` lists them, `--show` prints one as TOML. A file of bare criteria (a preset from before profiles) reads as
the default profile with those criteria. Before a run the engine tidies the profile (`Profile::tidy`): text
trimmed, empty categories and blank lines dropped, category ids from names where missing, unique, never `none`.

Settings (`settings::Settings`, TOML like a profile) are what this installation runs: the language and vision models
set up here (each a provider and model with its address, its size when the runtime said, and what Setup offers it as:
`ModelSetup::kinds`), the speech models set up here (`SpeechSetup::offered`: none chosen yet, the ones downloaded,
else the build's default), where speech models are kept, and whether to transcribe on the GPU. They're kept as
settings profiles in `<data folder>/settings/` (one for a desktop and one for a laptop, say), the one in use named in
`<data folder>/vodstudio.toml`; VODStudio's `default` sets up no models. Job profiles and settings profiles are one
kind of store (`store::Stored`: a folder of TOML files named by id, the ones VODStudio ships, a user file with a
shipped id holding the user's changes to it). A job profile names the language model and speech model a job uses;
settings fill in the rest as a request is built (`Settings::apply`, by the app's Start and checks and by the CLI's
request builders, `--settings` picking one): the model's address when the profile has none, GPU use always, the speech
models folder when the request has none. The pipeline never reads settings: a `RunRequest` is complete, so `Profile`,
`RunRequest`, job files and their migrations don't change, and `--model`, `--base-url` and `--cpu` still win. API keys
stay in the OS keychain, per provider. `vodstudio models` is the model catalog from the command line (see Models);
`vodstudio speech` is its old name for speech models, kept for one release.

## Models

Language and speech models share one catalog (`catalog`) and one vocabulary, in the engine, the CLI (`vodstudio
models`, `--kind speech` for speech models) and Settings:

A PC keeps models in a place (`catalog::Place`): a runtime at an address keeps language models, the speech models
folder of the settings in use keeps speech models. What's held, installed, deleted and offered is asked of a place;
what's out there (recommended, search, variants) of a kind.

- **Held** (`catalog::held`, one list for a model browser's "On this PC", Settings' model picker, Setup's speech
  models and `vodstudio models`): language models are a runtime's (Ollama's `/api/tags`; LM Studio and llama.cpp
  manage their own, so they're listed, not managed); speech models are the whisper.cpp files in the speech models
  folder, and the ones Setup offers before they're downloaded (a run downloads them); each says whether the settings
  in use offer it as the kind asked for (vision: the runtime's models with vision support, all of them where it can't
  say), and a language model what it can do besides writing text (`vision`, `audio`, ...), as its runtime says for
  nothing (`Held::can`).
- **Recommended**: a curated list per kind (language: `llm::SUGGESTED`; speech: notes on the official files), each
  with whether it fits this PC (`Resources::fit_capacity`: its largest GPU's memory, then its RAM, nothing else
  running), whether it was tested with VODStudio, and what it can do besides writing text (as the library said of its
  family when the list was made).
- **Search**: language models from Ollama's library, then Hugging Face's API (GGUF repositories by downloads; known
  uploaders of model files and the makers' own organizations first, then the rest, marked; embedding and speech
  repositories left out); speech models from the official whisper.cpp files, offline, then whisper.cpp fine-tunes on
  Hugging Face (speech recognition repositories with `ggml…bin` files: the most downloaded matches and every
  repository named for ggml, as a repository of whisper.cpp files alone counts no downloads; known uploaders first).
  Ollama's library has no API: its search page is read as a best-effort source (cloud-only and embedding models left
  out), tested against a trimmed copy so a redesign breaks a test rather than the app. A search looks in every source
  of its kind (`catalog::sources`) or in one (`--source`, a menu in Settings); a source failing leaves the others'
  results, and its failure shows when nothing was found. Vision models are searched where language models are, held to
  vision support, with or without words (the library's own filter, with its filter for models to download; Hugging
  Face's image-text-to-text repositories), and what a site returns is held to its own word on each model. A search
  runs on Enter or a change of source, never per keystroke; the query goes to the sites searched, and the screen says
  which; installed and recommended models need no network.
- **Variants**: a found model's installable forms, each with its download size and fit, the best fit marked (the
  largest that fits the GPU with a quarter to spare for a run's context and the desktop, else the smallest that fits,
  of the tags that answer directly where one of them fits; the curated list's best fit is its highest-ranked model
  that fits that way): Ollama tags (from the model's tags page: those without a dash, one a size, and those that end
  in a manner, `-instruct` for answering directly and `-thinking`, each saying its manner; a plain tag and a manner
  tag that the registry has as one model are listed once, as the plain tag; other dashed tags name a quantization, a
  file format or a cloud model; what the model can do besides writing text, from the same page; size, parameters and
  quantization from the registry's manifests; a cloud-only tag isn't there), Hugging Face GGUF quantizations (from the
  repository's file list; the quantization is the file name's last part, `UD-` kept; one split into several files
  can't go through Ollama's registry, which refuses sharded GGUF, so it's shown as not installable), speech files
  (plain, English only, quantized), a fine-tune repository's whisper.cpp files (each header read with a range request:
  its shape, English only or not; a file that isn't a whisper model can't be installed).
- **Install**: into Ollama (`/api/pull`; `hf.co/<repo>:<quant>` for Hugging Face; progress, Cancel, resumed next
  time), or a speech file downloaded to the folder and checked against its SHA-256, pinned for an official file, the
  repository's for a fine-tune (`catalog::install`, `catalog::install_speech`; progress, Cancel). **Delete**
  (`catalog::delete`): from Ollama, or the file; the settings in use forget it (`Settings::forget`), a language model
  only at the address it was deleted from. **Offered in Setup**: the settings in use (`Settings::offer`: a language
  model by its runtime's place and its tag, a speech model by id; a settings file keeps a language model's provider,
  tag and address, and `ModelSetup::place` reads its place back).

A speech model is a whisper.cpp file with a shape: its header (the first 48 bytes) gives its vocabulary (51864
tokens: English only; 51865 and 51866: multilingual), its encoder and decoder layers, its width and its mel bins
(`models::Shape`). The official files are known by id (`models::WHISPER_MODELS`, each with its SHA-256); a fine-tune
from Hugging Face by its repository and file, `hf.co/<repo>:<file>` (as Ollama names a Hugging Face model), stored as
`hf.co/<repo>/<file>` in the speech models folder: the path is its identity, so nothing else records it. Its
download is checked against the repository's SHA-256 (Git LFS), and its header is read before it's listed (an HTTP
range request) and again before a run, so an English-only model with a language other than English is a problem a
run reports before it starts, whatever its name.

Moment cuts come from word timings (`WordTiming`): an official file's words by the alignment heads whisper.cpp knows
for its family (`dtw_preset`), a fine-tune's by every head of its top two decoder layers (all of them in a two-layer
decoder). Measured on ten minutes of stream talk, word starts against each model's own alignment heads
(`word_timing_methods`, on demand, CPU):

| Method | Median gap | 90% within | Within 0.2 s |
|---|---|---|---|
| small: top decoder layer | 0.10 s | 1.04 s | 69% |
| small: top 2 layers | 0.10 s | 0.64 s | 76% |
| small: top 4 layers | 0.08 s | 0.46 s | 81% |
| small: whisper's estimate | 0.49 s | 2.73 s | 24% |
| small.en: small's heads (same shape, other weights) | 0.16 s | 0.38 s | 66% |
| small.en: top 2 layers | 0.04 s | 0.34 s | 84% |
| small.en: own heads, against small's words | 0.02 s | 0.16 s | 91% |
| distil-small.en (4 layers): top 2, against small's words | 0.04 s | 0.54 s | 82% |

So a fine-tune doesn't borrow its base family's heads (they may have moved: small's on small.en are worse than the
top layers), nor whisper's estimate. More layers align a little better but cost memory: whisper.cpp aligns each 30-s
window in working memory of a set size and aborts the process when it runs out (every head of small's 12 layers
did), so it's sized by the heads used, 8 MB a head. On that stretch distil-small.en (f16) heard 516 words where
small-q5_1 heard 936, and ran slower on the CPU (6.2x real time against 8.5x): fine-tunes are offered as found, not
recommended.

`Criteria`: categories with descriptions, include and exclude lists, length range, a strictly worded 1-5 scale, the
user's notes about the video, signal weights. The UI edits them as forms; the generated text is editable as
`custom_prompt`. The transcript format note and the output contract are always added by the engine, so an edited
prompt can't break parsing.

Each category is a highlight or not (`highlight`, on unless set off). The model finds moments in every category;
highlights are ranked first, win overlaps with moments for review, and are the only ones in a montage, while the
rest are listed for review (lists, selects). The flag is deliberately not part of the prompt, so changing it keeps
the judge's fingerprint and a rerun reuses every verdict: only ranking and export run again.

Every model call is structured output against a JSON Schema; replies that don't validate are retried once, then
reported.

## Bumpers

None or a user clip (`BumperSettings`), with a length and an option for one at the start and end.

## Agent API

Everything the UI can do, an agent can do, with the same engine:

- **CLI** (`vodstudio`): every command takes `--json` and prints one JSON value (errors as `{"error": ...}`);
  progress goes to stderr, only when it's a terminal; Ctrl-C stops a run at the next safe point. Commands:
  `profiles`, `models`, `resources` (free RAM/VRAM, does a model fit), `probe`, `transcript`, `transcribe`,
  `prepare`, `select`, `run` (`--profile`), `job` (a `RunRequest` in JSON, as the app sends it and job files keep
  it), `check` (what keeps a request from running), `eval`, `serve`.
- **Local HTTP API** (`vodstudio serve`, axum): loopback only until it has authentication (it can read VODs and
  spend API credits). `/v1/health`, `/v1/profiles` today.
- **MCP server** (planned, `rmcp`): tools such as `list_vods`, `probe`, `transcribe`, `get_transcript_window`,
  `list_profiles`, `run_selection`, `submit_moments` (an agent's own picks go through the same grounding), `export`.
  This is how subscription models do the reading: the user's agent pulls transcript windows and submits moments.

## Desktop app

A user starts with nothing but a VOD. The window is a step flow over the engine (`app/src-tauri` commands are thin
calls into `vodstudio-core`; the run itself is the same `RunRequest` that `vodstudio job` reads):

- **VOD**: drop a file (Tauri's drag-drop event) or pick one; it's probed (duration, size, fps, audio). Recent runs,
  "Open saved results" and dropping a job file reopen results from the `.vodstudio` file without running again.
- **Setup**: the part of the VOD to process (all of it, or a segment: two handles on a track under a larger player,
  dragging one shows its frame, the playhead between them, typed times for precision, "start/end at playhead"; it
  belongs to the VOD, so it isn't a saved setting); what to find (the user's own categories, each a highlight or not,
  shown as chips and edited in a dialog since there can be many; good moments and things to skip, one input each;
  scoring scale, moment lengths, the "About this VOD" box for `context` (what the video is, who's on it, what's
  going on), the generated prompt and an optional custom one; the criteria are checked the way `Criteria::validate`
  checks them), all of it a
  profile picked and saved at the top (save, save as new, discard changes, delete or reset a shipped one), the
  models (a language model and a whisper model of those set up in Settings, a profile's model that isn't set up there
  shown as such; a fit hint from free VRAM and RAM, and a warning before starting one that
  doesn't fit), the transcript (language, names to expect one each; or an existing transcript; a transcript an
  earlier run left in `Work/` is reused and the screen says so), outputs (montage length and bumper, selects gap,
  lists, transcript formats, output folder) and an Advanced drawer (windows, scoring, merging, trim rules,
  temperature). Hints follow the settings (window length, picks) rather than fixed numbers. Settings, edited criteria
  included, persist in the window's storage.
- **Settings** (a header button, on any screen but a run's; it opens over that screen, which keeps what's on it):
  settings profiles (switch, new, copy, delete; changes save as they're made); language models: add one (provider, address, the API key when it needs one, a connection
  check whose result stays on screen with the address, the number of models and the time it ran, then a model the
  runtime has), test one (one structured question, the way a run asks), remove one; for Ollama, and for speech
  (with the models folder, opened in the file manager on request, and GPU use), one model browser (see Models):
  installed (offered in Setup or not, Delete), recommended (fit, tested), and a search, with a menu for where it
  looks, whose results open to their variants (size, fit, best fit), downloaded with progress (Cancel stops it); a
  query that's a tag (`name:tag`, `hf.co/<repo>:<file>`) also offers that tag as typed.
- **Run**: the run's full settings; per-stage progress, each stage expandable to what it did (its `detail` records:
  speech chunks, the detected language, judged windows with their verdicts and times, files written) and, while
  transcribing, the latest lines; elapsed time and the time left in the current stage (from the median of recent
  progress rates, which a resumed stage replaying its log or a model loading doesn't skew; later stages show no
  estimate rather than a guess); notes and warnings; the live log (every record), exportable as text; Stop (the
  run's cancel token), Resume.
- **Results**: summary, the moment list (filter by category, sort by rank, time, length, score or category either
  way; highlights and moments for review apart) with a player that plays each moment from the VOD between its in and
  out points (the asset protocol, allowed per file), the job file and output files with what each is for and how to
  import the timelines, the log of every run (searchable, exportable as text), and "run again" with the exact
  request the job file keeps.
- **Memory**, in a status bar along the bottom of every screen: RAM and GPU memory in use and in total, polled every
  3 s, with a marker where the planned or running run takes them (about: whisper's model file x1.5 plus the audio as
  16 kHz floats; a language model's file x1.1, on the GPU as far as it fits), what VODStudio and the model runtime
  hold (Ollama's `/api/ps`) with Unload, and the room left for other programs; details open upward.

Copy is terse: no "the" where it isn't needed, and no numbers the user can change written into the text. File and
folder pickers start where their field points: the folder or file shown (a folder's picker inside it, an output
folder's in the folder it goes in), or the nearest folder above it that's there; a saved log starts in the job's
output folder.

Still to come: Review (keep, reject, nudge cuts, re-rank) and Export (re-export the reviewed list in other formats).
The window keeps its own data (settings, web cache) in the OS's per-user app data folder, or in
`VODSTUDIO_DATA_DIR` when that's set.

## Workspace

```
crates/vodstudio-core     engine: transcripts, criteria, providers, moments, timelines, pipeline types
crates/vodstudio-cli      `vodstudio` binary
crates/vodstudio-server   local HTTP API (MCP later)
app/src-tauri             desktop app (Tauri v2): window and commands
app/ui                    its screens (Svelte + TypeScript; `app/package.json`, built to `app/ui/dist`)
profiles/                 the profiles VODStudio ships (TOML)
```

## Data model

Every document VODStudio writes says what it is and which version, is checked when read, and records what decides
whether it can be reused.

- **Transcript** (`Work/transcript.json`; imports): `format` `vodstudio-transcript`, `version`, and `provenance`
  (engine, speech model, language asked, voice activity detection, vocabulary). `Transcript::validate` checks finite,
  non-negative times, spans in order, segments in time order and words inside their segment, naming the first bad
  segment; imports from other recognizers are checked the same way. A cached transcript is reused only when it
  answers the run's speech settings (`Transcript::answers`: same model and vocabulary, in any order; language as
  asked, or any when detected), so new names transcribe again; one kept before the vocabulary was has none.
  Transcripts made elsewhere answer any settings, and an imported one is used as it is.
- **Model replies**: parsed against the schema the request sent, then checked against it (`Verdict::check`: score
  1-5, a category of the criteria or `none`), because some OpenAI-compatible servers don't enforce schemas. A reply
  that breaks a rule is invalid: retried once, then the window is logged as failed.
- **Profile** (`<data folder>/profiles/<id>.toml`; shipped in `profiles/`): `format` `vodstudio-profile`,
  `version`; a newer version is refused. `RunRequest` is a profile with what belongs to the VOD (VOD, segment,
  output folder, transcript file, speech models folder), the profile's fields flattened next to the VOD's
  (`#[serde(flatten)]`): requests and job files from before profiles read unchanged, and the UI reads
  `request.criteria` as before. A job file's `summary.request` is the tidied request the run used; "Open in Setup"
  loads it unchanged.
- **Settings** (`<data folder>/settings/<id>.toml`): `format` `vodstudio-settings`, `version`; a newer version is
  refused. `<data folder>/vodstudio.toml` (`format` `vodstudio-state`) names the settings profile in use; without it,
  or when that one is gone, `default`.
- **Job file**: `format` `vodstudio-job`, `version` (3: the request holds the run's settings, the summary no
  copies; 2: log records; 1: text lines); a newer version is
  refused, an older one migrated on its raw JSON a version at a time; moments are checked (pieces with finite times
  in order, unique ranks).
- **Types the UI receives** derive `ts_rs::TS`: `cargo test` writes their TypeScript to `app/ui/src/lib/bindings`
  (64-bit integers as numbers, `.cargo/config.toml`), so the UI's types can't drift from the engine's.

## Pillars

1. **Transcription**: every moment is found in the transcript; recognition quality bounds everything after it.
2. **Customization**: users define what to find and how it is cut; nothing assumes one kind of VOD or edit.
3. **Selection**: a language model selects, ranks and evaluates moments; times come from the transcript.
4. **AI support**: local models first, frontier APIs second; both reliable under failures.
5. **Diagnostics**: a run's settings, progress and outcome are visible during and after it, in one place.
6. **Profiles**: saved settings, applied to any VOD.
7. **Performance**: responsive UI, low memory, steady throughput; no stalls.

## Design method

- Before adding, find where the need already exists in the system and fold it into that.
- A change that needs a follow-up change did not close. A good change removes code or rules.
- Code holds what works. A planned feature lives in this document until it is built, not as a variant that fails at
  run time.
- Describe the shape here before reshaping it.

## Refactor plan

Each fold: where the code is now, the seam, the fold, and the check that closes it. One commit per fold; tests
green and a headless demo-clip job after each.

0. **Data model** (all pillars). Done: see Data model above. Closed: `api.ts` declares no types, and each validator
   has a failing-input test.

1. **One record stream** (diagnostics). Done: `LogRecord` (see Job file above) replaced the `StageStarted`,
   `StageFinished`, `Detail`, `Note`, `Log`, `Failed` and `Done` events and the log's text lines; `JobEvent` is
   `Record`, `Progress` and `Heard`. Job file version 2 stores records. The Run screen's steps, notes and live log
   and the Results log (filtered by stage, kind and text) render them; the CLI prints them. The transcriber reports
   whether voice activity detection loaded, after loading, with the model's load time; a failure is a warning.
   Subtracted on the way: the `Ground`, `Rank` and `Trim` stages (never started: selection does them inside
   `select`) and `JobEvent::Failed` (never sent). `progress` isn't a record kind: progress is live only.
2. **One run schema; profiles** (customization, profiles). Done: `Profile` (see Profiles above and Data model);
   `RunRequest` = VOD, segment, output folder, transcript file, models folder and the profile, flattened; `Job`,
   `into_parts`, `RunRequest::of`, the app's `Settings`, `buildRequest` and `criteriaFor` are gone (the engine
   tidies instead); `RunOptions` keeps the work folder, tools and cancel token; `RunSummary` dropped its copies of
   the criteria, model and strategy (the request has them). Presets became shipped profiles; `Criteria` lost its
   preset id and name (the profile's name). Setup edits a draft of a profile; Results' "Change settings and run
   again" opens the run's request in Setup unchanged. The app's settings from before profiles carry over once as an
   unsaved profile (criteria, notes, model, speech, folders; outputs and Advanced start from `default`).
3. **Validation in one place** (customization). Done: `RunRequest::problems` (with `Criteria::problems`) lists
   everything that keeps a request from running, a sentence each, on the profile as a run tidies it: the VOD and
   transcript file exist, a speech model it knows, a model and (off the built-in runtimes) an address, categories
   named, lengths, windows, scores, cuts, temperature, a montage with a highlight category. `run` refuses an invalid
   request before making any folder; the app's `validate` command feeds Setup's list (and Start checks again);
   `vodstudio check <request.json>` prints it. The TypeScript `problems()` and `playable()` are gone (the backend
   says whether the player plays a run's VOD in `RunOutcome`). Only the montage length's m:ss text, which the
   engine never sees, is checked in the UI.
4. **Transcription as stages** (transcription, performance). Done: `speech/` (`audio`, `language`, `cleanup`, the
   stage loop over an `Engine`, whisper.cpp as one): one chunk of audio in memory, drops counted per filter in each
   chunk's record. The streamed plan makes the same cuts and loudness as the whole audio did (a test holds it to
   the old algorithm), so transcripts are unchanged: the demo clip came out identical from the old and new builds.
   Not done here: a voice activity map of the whole VOD, to cut chunks in silence and skip long silences
   outright. It changes what the recognizer hears at each cut, so it waits for a measured comparison against the
   answer key (fold 8 measures transcription).
5. **Pipeline by stage** (all pillars). Done: `pipeline.rs` (1457 lines) is `pipeline/`: `request` (what a run is
   asked, and its checks), `project` (the output folder), `stages` (stages, records, progress, timing), `prepare`
   (probe, transcript, audio, signals), `export` (timelines, lists, transcript files), `results` (summary and job
   file), and `mod.rs` running them with selection between; the tests in their own file. Paths outside stay
   `pipeline::...` (re-exported).
6. **Provider layer** (AI support, performance). Done (6a):
   - Request policy (`llm::send`): 4 tries, waiting 1, 2, then 4 s, or what `retry-after` asks (up to 30 s), after
     a failed or dropped connection, a timeout, 408, 409, 429 or a 5xx (529: overloaded). A local runtime is
     retried only after a dropped connection or a timeout: one that isn't running, or fails a request (out of
     memory), fails the same way again, and a connection check stays one try so it answers at once. The invalid-reply
     retry stays a layer above (`complete_checked`). Retries are counted per window and shown in its record.
   - Keys (`llm::keys`): in the OS keychain (Windows Credential Manager, macOS Keychain, Secret Service), under
     service `VODStudio` and the provider's id; `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY` work too.
     `connect` reads them; the app's Setup has a key field (saved to the keychain only), the CLI `vodstudio key set
     | status | delete` (set reads stdin). A test runs a whole job with a key and finds it in none of the files.
   - Claude (`llm::anthropic`): API version 2026-10-21, which takes no `temperature` (a profile's temperature
     doesn't apply; it still names the judge's log); `max_tokens` at least 16,000, since thinking counts toward it
     and is always on for current models; schema keywords the API rejects removed (the engine checks replies
     itself); the system prompt marked for caching, and the first window judged alone so it writes the cache the
     rest read; the prompt's tokens counted with the cache's; refusals and cut-off replies reported. Tested against a
     mock server only: a live run needs API credits.
   - Windows judged `concurrency()` at a time (4 for an API, 1 for a local runtime), in order (`buffered`), so the
     log and progress keep window order.
   - Closed: a run survives a busy API and a dropped connection (mock server), and no key reaches a file.
   - Done (6b): the `ChunkReader` strategy (see Selection), tested against mock replies. The window judge's prompt
     and log fingerprint are unchanged (earlier runs' verdicts are still reused); how well chunks find moments is
     measured in fold 8.
7. **Subtraction** (method). Done: FCPXML, EDL and OTIO export, Clips, preview render, generated bumpers and the
   Gemini provider kind (Gemini works through its OpenAI-compatible endpoint) are gone from code and listed under
   Roadmap. `ChunkReader` is built in fold 6; `vodstudio-server` stays (the agent API is part of the design).
8. **Performance, measured** (performance). Done: the record stream carries each speech chunk's speed (times real
   time, in its message and `data.speed`), each window's latency, tokens and retries (`data`), and each stage's time
   and VODStudio's own peak memory (its private working set, which Task Manager shows, or its resident set; sampled
   every 200 ms; a local model runtime is a process of its own), also in `RunSummary.stages`. Transcription records
   VODStudio's memory before the speech model loaded and after it was released, the run's last record its memory then
   and when the run started. First numbers, the 10-minute demo clip on a desktop CPU (small-q5_1, debug build): one
   chunk, 72 lines, 1071 words in 1 min 08 s, 8.8x real time; stages: probe 2 MB (0.3 s), extract audio 2 MB
   (0.6 s), transcribe 840 MB (1 min 09 s), signals 23 MB (1.3 s); 2 MB before the model loaded, 22 MB after it was
   released. On a desktop GPU (large-v3-turbo, CUDA build): 21x real time on the same clip. What they settle:
   transcription's memory is whisper.cpp's model and beam-search state, not audio (a chunk is 38 MB), so with
   streamed audio (fold 4) a 4-hour VOD is expected to peak about where this clip does (not measured yet), where it
   held 0.9 GB more before; whisper.cpp is built Release even in debug builds (whisper-rs-sys forces it), so a
   release build of the app doesn't speed up transcription; API models judge windows four at a time (fold 6). On the
   GPU, a dropped model left the CUDA runtime it started, and resetting it still left the CUDA driver's share (350 MB
   in a test) until VODStudio closed: transcription now runs in a worker process, which gives all of it back when it
   exits (see Decisions). Still to measure on real VODs: window latency with a local model and with Claude,
   and whether skipping long silences (a voice activity map of the whole VOD, fold 4's open item) pays for
   itself.

Order: 0, 7, 1, 2, 3, 4, 5, 6, 8 (subtraction early: less code to carry through the larger folds).

Second refactor, after the catalog, speech fine-tunes and the speech worker. Each fold as above; a CLI check in a
scratch data folder instead of the demo-clip job (selection is untouched).

9. **Subtraction** (method). Done: a search result (`catalog::Found`) lost `pipeline`, `likes`, `author` and
   `base_model`, filled in and read by nothing (the model browser and the CLI show its name, source, capabilities,
   parameters, downloads and note), and the replies' fields only they read went with them. Closed: tests; the
   bindings lost them.
10. **A PC's models, in one place** (AI support, profiles). Done: the engine's catalog holds a PC's models as it
   holds what's out there (see Models): `catalog::held` (`Held`: id, size, what it is, offered, downloaded),
   `catalog::install` and `catalog::delete` for both kinds, `Settings::offer`, `forget` and `offers`, a language model
   at its address (the open decision on forgetting a tag on every address closed with it). The app's
   `speech_models`, `catalog_installed` and `list_models`, its `Installed` and `SpeechModel`, `models::OnDisk`, the
   CLI's `language_cmd`, `speech_cmd` and `forget_in_settings`, the app's `forget`, `Settings::forget_model` and the
   picker's `isSetUp` are gone, and `ModelInfo` no longer reaches the UI. Closed: tests for `held` and `offer` (both
   kinds, one tag at two addresses); the CLI listed, installed and deleted tiny-q5_1 in a scratch folder.
11. **What the engine knows, said once** (customization). Done: the engine describes its providers
   (`llm::providers`, `ProviderInfo`: name, default address or none for another server, local, takes a key and from
   which environment variable, whether its runtime installs models), from one table (`ProviderConfig::known`, which
   `builtin` reads), `custom` (`OTHER_SERVER`) last; `AppInfo` carries them, and `catalog_sources` names each
   source's site (`SourceInfo`). The UI asks what a provider can do, not which it is: the model browser shows for a
   runtime that installs models, the address hint for another server, "manages its own models" for a local runtime
   that doesn't install, the memory monitor's loaded models for one that says. Gone: `providers.ts`'s table, `keyed`
   and `envNames`, the `Provider` union, the model browser's `site`. Closed: no provider id, default address, key
   variable or site is written in the UI outside what the engine sends (the llama.cpp server is one name again).
12. **Where models are kept** (AI support). Done: a PC keeps models in a place (`catalog::Place`: a runtime at an
   address, `Runtime { provider, base_url }`, or the speech models folder of the settings in use, `SpeechFolder`;
   `Place::kind` says which kind is kept there). `catalog::held`, `install` and `delete`, and `Settings::offer`,
   `forget` and `offers` take a place instead of a kind, a provider and an address, two of which speech never read
   (Setup asked for its speech models with an empty provider and no address); `same_address` became `Place::same`
   (one runtime at one address, each address as its provider resolves it), and a settings entry reads its place
   back (`ModelSetup::place`); a settings file is unchanged. The app's `catalog_held`, `catalog_install`,
   `catalog_delete` and `catalog_offer` take a place, and the model browser one `place` instead of a kind, a
   provider and an address. Discovery (search, recommended, variants, sources) keeps its kind: what's out there, not
   where it's kept. Closed: no call names a provider or an address for speech; tests for `Place` (sameness, kind,
   the shape the app sends), `held`, `offer` and `forget` with both places (one tag at two addresses); the CLI
   listed, installed and deleted tiny-q5_1 in a scratch folder (deleted again: not there) and listed Ollama's models.
13. **One box about the VOD** (customization). Done. Criteria carried two free-text fields that said the same kinds
   of things: `description` (the overall flavor, appended to the prompt's opening sentence) and `context` ("About
   this VOD", the prompt's last paragraph). VODStudio's own profiles used the flavor for rules their good moments and
   skip lists already stated; in use it described the video, so one description was split across both ends of the
   prompt. The fold: `description` went. A rule every moment shares is a good-moments item; a description of the
   video belongs in About this VOD, which stays the prompt's last paragraph. Measured on the 4-hour stream (9B judge,
   one run each; one run moves about 3 of the 20 published moments): the flavor's words as the first good-moments
   item kept the judge's calls within rerun noise (the same pick-or-not call in 209 of 233 windows, as for a rerun
   of one prompt; the same spread of scores; 14-15 of 20 against 12-13), while About this VOD moved into the opening
   sentence made it stricter (78 picks against 92-94, more 1s, fewer 4s; 10 of 20). A profile, request or job file
   with a flavor reads with its text first among the good moments, as measured (`Criteria`'s reading; profile format
   version 2, job file version 4), and so does a window's draft kept from before; the shipped profiles moved theirs
   the same way. `vodstudio run` and `select` take `--notes` for this VOD's notes. The speech vocabulary stays a list
   of its own (Setup's button takes names from the notes): deriving it from the notes would transcribe again after
   any edit that changes a name. Closed: no `description` in criteria, the bindings or the UI; tests read a
   version-1 profile and a request with a flavor (first among the good moments, final period dropped, never written
   back); the default profile's good moments open with its old flavor, as in the measured variant.

Order: 9, 10, 11, 12, 13.

Third refactor: hear, see, decide. Each sense reaches the deciding model as lines it reads: what was said (the
transcript), what was on screen (described by a model that reads pictures), then a second look at each pick before
it is kept. Measured before building, with a 9B local model on an 8 GB GPU, on two videos: a 4-hour stream with the
20 moments its editor published (and what frontier readers also chose), and a 4.5-hour recorded TV broadcast of a
team sport labelled play by play (47 notable plays, each replay and recap of them, every commercial break). The
measurement scripts stay outside the repository. One commit per fold.

14. **Requests say how to decode** (AI support). Done. A request set three sampling options and left the rest to
   the model's own defaults. One local model's default presence penalty (1.5) pushed the score digit, the first
   thing written, away from the digits of the timestamps just read: the printed score differed from the model's
   most likely score in 19% and 32% of judgments on the two videos (7% with the penalties off), and in the third
   hour of a video a score of 3 was never given. Adapters now send the penalties as none (Ollama:
   `presence_penalty` and `frequency_penalty` 0, `repeat_penalty` 1; OpenAI-compatible servers the first two, but
   not OpenAI's own API, which has none and whose reasoning models refuse the fields), and the judge's fingerprint
   carries a decoding mark, so a log written before is judged again. Closed: the adapters' tests see the options.
15. **The score the model meant** (AI support). Done. With the penalties off, a 9B model's printed score is yes or
   no (1 or 5); what grades a pick is the probability it gave each score. A request can ask for the alternatives of
   the tokens written (`JsonRequest::probabilities`, `JsonResponse::tokens`; Ollama returns `logprobs` with a
   schema; the other adapters give none yet), a verdict keeps its expected score in the judge's log
   (`Verdict::expected`, from `expected_scores`: score x probability over 1-5 at the score digit; none from a
   provider that gives no probabilities), and picks and moments carry it. Ranking orders by it, and the cut rounds
   it (`rank::passes`: 3.5 makes a minimum of 4); without it the printed score does both, as before. The cut is
   lenient on purpose: what passes is still ordered, so doubtful picks come last, and a stricter rule would let
   nothing reach a minimum of 5. The score is the first field, so its probabilities are read before anything is
   sampled and are the same on every rerun. Measured: cutting the stream at 4.0 leaves 43-46 moments of which 82-86% are
   ones a reader or the editor also chose, against 70 at 71% by the printed score; published moments among the
   first 30 by rank go from 6 to 8-9. Closed: tests for the adapter (asked for and returned; not asked: not sent),
   `expected_scores` (the digit's token, a second verdict, a word in a title), the cut and the order.
16. **A second look** (AI support, customization). Done. `Profile::check` (off unless a profile turns it on, until it
   has earned being on): each candidate is judged again on its own by the same model (`select::Check`). It reads the
   transcript around the line (75 s before, 45 s after, the line marked), the profile's Skip items under ids
   (`Criteria::check_prompt`), and the five moments both looks agreed on before it, since a window judged alone
   cannot know what was already picked. The reply says what is going on at the line, the Skip item that applies,
   the category and the score, in that order, decoded greedily. The two looks have to agree (`Checked::keeps`): when
   the second look names a Skip item, gives another category than the first pass (or none), or scores it under the
   minimum, the candidate is set aside for review. It is then no highlight, so it leaves the montage; it stays in
   the lists and the selects with why the looks disagree (`Pick::doubt`, `Moment::doubt`, printed under the
   Markdown list's "For review"). Nothing is dropped: a second look can be wrong, and a pick lost is not seen
   again. A pick both looks agree on takes the check's score and keeps the first pass's expected score for its
   place in the order. The check runs one candidate at a time in the order of the video, because what a candidate
   is told depends on what came before it; its log (`check-<model>-<fingerprint>.jsonl` in `Work/`) is keyed by the
   line's time and a hash of the text given, so a stopped run resumes and an answer is never reused for other text;
   a line two windows picked is asked about once. Measured on the broadcast over four first passes: 25 of 31 true
   picks stay highlights, 9 of 55 replays and recaps, 4 of 22 other false picks: precision among highlights 29% ->
   66% (49% without the same-category condition, which left twice the replays). On the stream that condition sets
   aside published moments (33 of 41 stay highlights, against 38 without it) at the same precision: where
   categories are a matter of taste, two looks naming different ones is not evidence, which is one reason the
   check is a profile's choice. One whole run of the engine on the broadcast: 11 moments with 4 true picks became
   4 highlights with 2 (36% -> 50%) and 7 for review with the other 2, one of them a touchdown whose call followed
   talk about the play before. Tried and left out: thinking in the check (about 87 s a candidate, often no answer);
   describing before scoring in the first pass (the model then picks nearly every window); shielding picks the
   first pass was sure of (an expected score of 4.5 or more: 2 true picks back for 8 false ones); without the list
   of earlier picks 45% of replays stayed; at temperature 0.2 68% of true picks stayed against 81% greedy. Closed:
   a mock model's two looks (one agreed, one with a Skip item and so for review with the reason; the later
   candidate told of the earlier; each line asked about once; a second run asks nothing); the CLI takes `--check`;
   Setup has the switch; the run log says what each second look found.
17. **What was on screen** (AI support, customization). Done. `Profile::check.screen` (part of the second look:
   nothing without it) with a model that reads pictures. After the first pass and before the first second look, the
   engine takes five frames around each candidate's line (8 and 4 s before, at it, 4 and 8 s after;
   `MediaTools::frame`: a JPEG 448 pixels high or the video's own height when that is less, nothing written to
   disk) and `select::Describer` has the vision model describe each. The check then reads them with the transcript
   as `[h:mm:ss] (on screen: ...)` lines, each after what was said at its time, told that such a line is not
   speech. The pictures never reach the deciding model (`JsonRequest::images` go to the describer only). Every
   candidate is described before any is checked, so a model of its own for the pictures and the language model are
   each loaded once. Descriptions are kept in `Work/` (`screen-<model>-<fingerprint>.jsonl`, by the line's time):
   candidates on the same line, a stopped run and later runs reuse them. Vision is a third role beside speech and
   language: `Profile::vision` names its model (none: the language model itself), in the runtime the language
   model runs in (`Profile::vision_model`); `LlmProvider::sees` asks the runtime whether a model reads pictures,
   and one that can't is refused before the first window is judged. Pictures go to models in Ollama; the other
   adapters refuse them for now. A file without a picture is said so, and its second looks read the transcript
   alone.
   Measured before building, over four first passes on the broadcast: frames given to the check as pictures made
   the 9B model reject more of everything (true picks kept 81% -> 55%); described first, 87% of true picks and 25%
   of replays kept, and all 20 published moments of the stream kept. The describer is told to report things,
   people, activities and on-screen graphics; asked for one sentence a frame it began to conclude ("a replay") and
   was wrong at a live call. One whole run of the engine on the broadcast, 11 moments with 4 true picks: the second
   look alone left 4 highlights with 2 of them, reading the screen 5 highlights with 3 (36% -> 50% -> 60% of
   highlights true); the fourth, a long gain, is for review either way (scored under the minimum on the second
   look). The 9B model describing its own frames takes about 8 s a line; a frame costs it about 280 tokens. One whole
   run on the stream, 69 moments: the second look alone set 11 aside, 3 of them moments its editor published;
   reading the screen set 6 aside, 1 of them published (of the 14 published moments found, 13 stay highlights
   against 11), in 17 minutes against 2 and a half.
   What the live runs changed. The reply names each frame (`frame_1` ... as its keys): asked for a list, the model
   wrote such names as entries of their own in 3 of 16 replies, so descriptions slid to the wrong frames or the
   reply ran to its limit; with the names as keys all 16 came whole. A greedy request whose reply is invalid is
   sent again sampled (`complete_checked`: sent the same way it would come out the same). A line whose frames
   can't be read, or whose reply stays invalid, has no description and its second look reads the transcript alone;
   a model that has described nothing by the third line is not asked about the rest, and the run warns that
   nothing was described. A dedicated 8B vision model whose default tag thinks whatever it is told never reached
   its reply (5 minutes a line until stopped): the adapter now names that case. A frame cost that model about
   1,050 tokens, four times the estimate, so a reply that runs out of room is sent again with the room its prompt
   and reply need, where it used to get twice the room (memory the GPU didn't have). That model's tag that answers
   directly described all 16 lines, at about 30 s a line with part of it running from RAM, and the run ended as
   with the language model's own descriptions: the same 3 true picks among the highlights, and one replay more. On
   an 8 GB GPU a model of its own for the pictures bought nothing over a language model that reads them itself.
   Setup lists a vision model with the language and speech models: none, the language model itself, or another
   set up where the language model runs. Picking one turns the second look on, and the runtime is asked at once
   whether the choice reads pictures (`model_sees`); Start waits on a model that can. Results says why a pick is
   for review. Closed: a mock vision model's lines reach the check's text, in a selection and in a whole run on a
   generated video (real frames, JPEG, no taller than the video); a model that cannot read pictures is refused
   with a sentence before anything is judged; one that describes nothing is not asked for long; the CLI takes
   `--screen` and `--vision-model`.

18. **A sense can fail** (dependability, AI support). Done. Hearing and seeing are the perception layer: each
   gives the deciding model lines to read, and each works without the other. The deciding model is the judgement
   layer. The rule: a sense that fails takes its lines with it and nothing else. The run goes on with the lines it
   has and says which sense was lost, why, and what that does to the results: in the log as it happens
   (`Stages::lose`), in `RunSummary::lost` (the job file, `--json`), at the top of the Markdown list, in the CLI's
   output and in Results. The user can then set it right and run again; answers already given are reused. The
   deciding model has no such leave: deciding is what a run is for.
   - `senses::Sense` (hear, see) and `Lost { sense, whole, reason, effect }`; `Sense::effect` is the sentence about
     the results.
   - See lost: the vision model can't read pictures or isn't there (asked of its runtime before the first window
     is judged), has described nothing by the third line, leaves lines without a description (lost in part), or
     the file has no picture. Second looks read the transcript alone. The describer hands back what it lost
     (`DescribeTotals::lost`); only a cancelled run and a log that can't be written are errors. One request its
     runtime fails costs that line; three in a row end the asking. A reply the runtime stops because the model
     repeats one token (Ollama reports it as a server error) is an invalid reply for every layer: asked again,
     sampled, and at most one answer lost. Before that distinction one such reply ended a whole video's watch a
     third of the way in.
   - Hear lost: the file has no sound, the sound can't be extracted, the speech model fails, a given transcript
     can't be read, or there is nothing said in it. (A speech model that isn't set up is still said before a run
     starts, with a request's other problems.) Without the sound's loudness alone, hearing is lost in part: loud
     lines aren't marked and cuts aren't moved to quiet spots. A stage that failed is failed in the log and on the
     Run screen (`Stages::failed`), not done.
   - Seeing on its own. Until this fold the picture was only looked at around lines picked from the transcript,
     so it could not stand in for hearing. With nothing heard and a vision model set, the describer watches the
     whole video (`watch_times`: a frame every 10 s, five to a request, the sets end to end) and
     `Screen::transcript` makes of what it wrote the transcript the first pass reads: a line a frame, its words
     spread over the time to the next. The same windows, judge, grounding (the quoted line must be one the model
     was shown; its time is the frame's), second look, ranking and trimming follow. The deciding model is told its
     lines are the picture's (`Selection::seen_only`), which also keeps its answers in a log of their own. No
     transcript file is written. With nothing heard and nothing seen the run stops, naming both and the ways out:
     there is nothing to decide on.
   - Decide: errors from the deciding model's runtime stop the run, as before. A judge, or a second look, that
     has answered nothing by the third request stops it too (`GIVE_UP_AFTER`: one number for every layer, and
     what follows is the layer's); until now such a run finished with no moments. Single windows without an
     answer are still counted and reported, and a second look without an answer leaves its candidate as first
     judged (`SelectionReport::check_unanswered`).
   Live, with a 9B local model: ten minutes of the broadcast with the sound removed ran in 3 minutes (13 requests
   to watch them, 61 lines), said "Hearing lost: this file has no sound", and its one pick was the stretch's one
   scoring play, quoted from the frame with the score graphic; the second look, with only the picture to go on,
   set it aside for review. The whole game with a vision model that isn't there finished as the run without the
   screen does, saying so. Closed: mock runs of each case (a vision model that can't read pictures: the run
   finishes and says so, before the first window; nothing said and a silent video: moments from the picture
   alone; the same without a vision model, and with one that can't read pictures: the run stops, naming what was
   lost; a speech model's file that is no model: the picture judges and the loudness is kept; no sound but a
   transcript: hearing lost in part; a judge and a second look that answer nothing: the run stops).

19. **Which sense leads** (customization, AI support). Done. The first pass reads one sense's lines, the other's,
   or both: a profile says which (`Profile::lead`, a `senses::Lead`: said, shown, both; said by default, as until
   now). Measured first, one run a mode, with a 9B local model on an 8 GB GPU. On the broadcast the picture
   leading proposed 9 moments with 6 real plays, hearing 11 with 4, both read together 17 with 8; every mode that
   watched found the two scoring plays whose live call is missing from the transcript. On the stream hearing
   proposed 69 moments with 14 of the 20 published, the picture 4 with 1, both together 113 with 16 (more of
   everything: 40 matched nothing in the reference, against 13; among its 20 best ranked, 16 matched against
   hearing's 17). No order wins on both, so the order is the user's, who knows the video; Setup names each by
   what it focuses on (Actions: actions and graphics, what is shown; Words: spoken dialogue and commentary, what
   is said; Both). The two first passes' picks pooled came out between the single senses and are not offered.
   - Said leads: as built (the closer look of fold 17 stays the second look's).
   - Shown leads: fold 18's path for a lost hearing, chosen. The whole video is watched (`watch_times`) and the
     first pass reads `Screen::transcript`, told that every line is the picture's. The transcript is still made,
     for the second look and for the transcript files.
   - Both: the first pass reads one timeline of said and shown lines (`select::merged`: what was said first where
     both start together), told which is which; a quoted line is found in either, and its time is the word's or
     the frame's. Transcript files hold what was said only.
   - A second look reads all that was perceived around a pick, whoever led (`Selection::shown`). Where a line
     said and a line shown start together, the pick's own line is the one marked (`check::marked` goes by the
     quote's first words).
   - A leading sense that is lost hands the lead to the other and the run says so (`Lead::with`): fold 18's
     "nothing heard, the picture is watched" is one of its four cases and no code of its own any more.
   - What a user may tune, by sense, in the profile and from the CLI (`--lead`, `--watch-every`,
     `--vision-model`; `Profile::seeing`, a `select::Seeing`). Seeing: the pace of the watch (10 s; with a frame
     kept every 20 s the broadcast's 6 real plays became 2, every 30 s none), the instruction to the describer
     (blank: the built-in one; another instruction is another describer, kept apart), the vision model, which a
     watch needs whether or not a second look does (`Profile::vision_model`). Hearing: the speech model,
     language and names, as before. Nothing unmeasured is offered.
   - Time. Watching is most of it: 63 of 85 minutes on the broadcast, against 8.5 for a first pass over the
     transcript. `Profile::asks` counts what a choice asks of the models for a video's length (windows to judge,
     sets of frames to watch), and Setup shows it under the choice. A count, not minutes: those are the model's
     and the machine's. Left for later: minutes from the pace a model was measured at on this machine (the run
     log has every request's time).
   - A watch is kept in its job's `Work/` (by model, instruction and pace): a rerun asks nothing, but a job under
     another name watches again, where a transcript is found in the VOD's own folder. Left for later.
   - Open end: the second look was tuned on spoken picks and sets aside real plays the picture proposed (an
     interception return in every mode). Its rule for a pick quoted from the screen is to be measured.
   Live, ten minutes of the broadcast with a small speech model, the engine once a lead: what was shown found the
   stretch's one scoring play (from the frame with the score graphic), what was said and both found nothing; one
   window each way, so no more than that the three run. Closed: mock runs of each lead in a selection (the
   requests show which lines the first pass read; the second look reads both, with one line marked) and in a
   whole run on a generated video (the watch before any window, the transcript still written, the watch not made
   again for the next lead); a model that can't read pictures hands the lead to what was said; `Profile::asks`.

20. **Pictures through every adapter** (AI support, dependability). Done. A request's pictures (`JsonRequest::images`)
   are each adapter's to encode, as its text is: Ollama's `images`, an `image` block a picture in Anthropic's Messages
   API, an `image_url` part a picture (a data URL) in OpenAI-compatible chat completions, which is also how Gemini, LM
   Studio, llama.cpp and other servers are reached; pictures first, in order, then the text that asks about them
   (`llm::picture`: base64, and a picture's media type by its first bytes). Every provider whose models read images
   then gets the second look's screen and all three leads with the perception the engine already has: the video stays
   on the user's machine, frames leave it only for the model that describes them, and times stay the engine's.
   - Whether a model reads pictures is what its runtime says, where it says, asked for nothing (`LlmProvider::sees`:
     Ollama's `/api/show`, Anthropic's Models API), and none where it can't: OpenAI-compatible servers have no such
     answer. Before a run shows such a model a frame it shows it two test pictures, each one colour (PNGs 64 pixels a
     side, built in `llm::picture`), and the model names them in order (`llm::test_sight`): proof that pictures
     arrive, several a request, in the order sent, which is what a describer's frames need. A server that drops what
     its model can't use would otherwise have the model describe frames it never saw: a sense lost without a word,
     against fold 18. A model that fails the test, or whose server refuses the pictures, is seeing lost before
     anything is judged, in the test's words or the server's (`select::can_see`, once a run; a describer's own guard
     asks the runtime only).
   - Setup asks only what a runtime says for nothing (`model_sees`: no request is paid for, and no local model loaded,
     because a screen was shown), and says when frames leave the machine for the model that describes them
     (`ProviderConfig::local`). The model test (`vodstudio models --test`, Settings' Test) also says whether the model
     reads pictures, asked the way a run asks: a user finds out before a run does.
   - A run's token count includes its pictures (the watch's sets of frames and the closer looks, whenever they were
     described): a user of an API pays for them.
   What the live runs changed. No key for a paid API was at hand, so the OpenAI-compatible path ran against a local
   runtime's compatibility address: a 9B model that thinks before it answers named the two test pictures, and a
   text-only model was refused by the server in its own words ("Multimodal data provided, but model does not support
   multimodal requests"), which the model test reports as they stand. A model's thinking counts toward a reply's cap
   there, as on the APIs whose models think: the model test's reply, capped at 20 tokens, came back cut off with
   nothing written. The adapter now finds such a model out by a reply (its thinking returned or counted, or the reply
   cut off with nothing written, not even white space) and gives it room from then on (`THINKING_ROOM`, 16,000 tokens,
   what the Anthropic adapter always gives); a reply cut off on the way counts toward the tokens the answer took. Room
   is not speed: in a context of 4,096 tokens, that server's own choice, 6 of 13 sets of frames and the first window
   ended with the context full of thinking, about two minutes each (seeing was lost in part, and said so), and in one
   of 16,384 a set took minutes. A reply cut off well short of its cap is now reported as stopped by the model's
   context, which its server sets. With a vision model that answers directly, in a context of 8,192 tokens, three
   minutes of a broadcast ran whole: the test, 4 sets of frames in 38 to 64 s each, 3 windows in 6 to 11 s each, and
   the stretch's scoring play found from the picture's lines, 27,710 + 2,014 tokens in all.
   Not in this fold: a watch asks about one set of frames at a time, where an API serves several at once; the frame
   size was chosen with a local model and is untested with the APIs' own; nothing asks a model to think less on these
   servers (that runtime's address stops the thinking when sent `reasoning_effort: none`, but no one value is taken by
   every server, and whether a judge is better for thinking is unmeasured). Closed: mock servers of each API's request
   shape (pictures before the text, PNG and JPEG named; the Models API's answer, and a server without one); the sight
   test passed, failed (named in the wrong order, guessed) and refused; a model given room by each sign of thinking,
   another model of the same server left alone; a whole run through an OpenAI-compatible mock (the test once, before
   the first frame; five JPEG frames a request; their tokens counted) and one whose model fails the test (what was
   said leads, and the run says why).
21. **Eyes of their own** (customization, AI support). Done, after fold 24. The vision model runs where it is set up,
   which need not be where the language model runs: a profile's `vision` names its provider as its `model` does, and
   `Profile::vision_base_url` its address (none: where the settings in use say it runs, which `Settings::apply` fills
   in as it does the language model's; else the language model's address when the provider is the same).
   `RunRequest::vision_provider` says where that is when it isn't the language model's runtime, and a run connects to
   it (`run`: one connection when both run in one place). The picture source carries its runtime
   (`ScreenSource::provider`), so the describer, whether it watches or takes a closer look, asks the runtime its model
   is in, and the model is unloaded there. "Vision model must run where the language model runs" went; a vision model
   on another server without an address is the problem said instead.
   - A vision model's runtime that can't be reached (a server that is down, an API without a key) is seeing lost, said
     before anything is judged; the run goes on with what was said (fold 18's rule for a perception layer).
   - Setup's vision model picker lists the vision section's models wherever they run; frames leaving the machine and a
     missing API key are said for the vision model's runtime, not the language model's. The CLI takes
     `--vision-base-url`.
   Closed: a whole run with the language model in one runtime and the vision model in another (the watch's requests
   all go to the second, every window to the first; the log says where the pictures go), and the same run with the
   vision model's runtime gone (seeing lost, the run goes on); where a vision model runs for a run and when its
   address is a problem; the settings filling in a vision model's address.
22. **Vision, where models are found** (customization, AI support). Done, before fold 21. A user who wanted a vision
   model to try had nothing to go by in Settings: no list said which models read pictures, a search needed a name, and
   a library family that comes in two manners showed only the tags that think before they answer. A vision model is a
   language model that reads pictures, in the same runtimes and the same catalog, so it gets no list of its own: what
   the catalog says of a model, in each of its lists, includes whether it reads pictures.
   - On this PC (`Held::sees`): what the runtime says of each model, asked for nothing (`LlmProvider::sees`; the
     Anthropic adapter keeps what a listing said, so asking of each model costs no request). Recommended
     (`Variant::sees`, from `Suggested::vision`): as the library said of each family when the list was made; every
     model on it reads pictures, so a user's language model can be its own vision model. A found model: the library's
     own word, as before (`Found::capabilities`), and its tags take it from the tags page already read.
   - A search can be asked for models that read pictures, with or without words (`catalog::search`'s `sees`; the CLI's
     `--search "" --vision`, a Vision box beside the search): the library's own filter, with its filter for models to
     download so that a page isn't spent on cloud ones, and Hugging Face's image-text-to-text repositories with GGUF
     files. What a site returns is held to its own word on each model.
   - A library model's tags are listed one a size, and where a family names a manner (`-instruct`: answers directly;
     `-thinking`) those tags too, each saying its manner. A plain tag is often one of them under another name: where
     the registry has one model for both (one configuration), the manner tag is left out and the plain tag says the
     manner. The best fit is a tag that answers directly where one fits: a run asks for the answer, not the thinking.
   - Settings marks each model set up that reads pictures (asked for nothing, as Setup asks; a test's answer where the
     runtime can't say), and a model to add from a runtime VODStudio doesn't install into says it in the list it is
     picked from. Its section was "Language and vision models", one list, until fold 24 gave each layer its own.
   Live: a local runtime's two models both say they read pictures; a search with no words for models that read
   pictures lists 15 library models to download, then the most downloaded GGUF repositories of that kind; with a
   family's name, its members that read pictures. A vision family's tags came out as 12 rows where 6 were listed: each
   size's plain tag says it thinks before it answers (the registry has it and its `-thinking` tag as one model), each
   `-instruct` tag that it answers directly, and the best fit on an 8 GB GPU is the 8B tag that answers directly: the
   one that worked as a describer in fold 17, where the plain tag never reached its reply. Closed: a trimmed tags page
   of a family in two manners (the tags kept, quantizations and file formats left out; twins listed once; the best fit
   answers directly; a family in one manner as before); what a runtime holds says which models read pictures, and a
   server that can't say says nothing; a speech search asked for vision is as it was; a listing's word on a model
   spares the request.
   Describers tried, once a vision model was easy to find: the layered check of fold 17 on the broadcast (108
   candidates over four first passes, the 9B checking each, 31 of them real plays, 55 replays or recaps of one), with
   three vision models that fit an 8 GB GPU next to the 9B describing its own frames. The 9B kept 27 of the 31 real
   plays in two runs of the check (replays 14 and 17 of 55); a 4B vision model (Qwen3-VL instruct) and a 4B-class
   multimodal model (Gemma 4 E4B) kept 24 each and let more replays through (21); a 2B vision model gave no
   description for 28 of 51 sets of frames, so its check read the transcript alone for most picks. The harness asked
   for a list of five descriptions; a run asks by frame name and gives a reply cut off more room, so the 2B is
   untested as a run would use it. Run twice on the same descriptions, the check called 11 of 108 picks the other way,
   and kept the same 27 real plays: three real plays fewer is at the edge of that noise, and with more replays kept
   both smaller describers lean worse, not proven worse. Time a set of five frames: Gemma 4 E4B 3 s, the 4B vision
   model 8 s, the 9B 8 to 12 s. So the language model describing its own frames stays the default, and Gemma 4 E4B is
   the one to measure next as the watcher of a whole video, where describing is most of the time.
23. **What a model can do, said once** (customization, AI support). Done. Fold 22 gave a model one word of what it can
   do, whether it reads pictures, in four places (`Held::sees`, `Variant::sees`, `Suggested::vision`, the app's
   `Sight`); a model can do more than one thing, and one that reads pictures and takes audio (Gemma 4) would have
   needed four more. What a model can do is a list, in the words the runtime and the library use (`vision`, `audio`,
   `thinking`, `tools`), as `Found::capabilities` already was: `LlmProvider::capabilities` (Ollama's `/api/show`,
   `completion` left out as every model listed does it; Anthropic's Models API, its image input as `vision` and its
   thinking as `thinking`; none from an OpenAI-compatible server), `Held::can`, `Variant::can` (the curated list's
   `Suggested::capabilities`, a library model's tags page), and the app's `about_model`. Whether a model reads
   pictures is read from that list (`LlmProvider::sees`, provided), and where a runtime can't say, the sight test
   proves vision alone.
   - Settings, the model browser and the CLI show what each model can do. The app shows it as the layers a model can
     serve, through one mapping (`app/ui/src/lib/layers.ts`): every language model can decide, so that goes unsaid;
     one with vision can see.
   - A model that takes audio is not a hearing layer: hearing gives every word its time (a quote's time comes from its
     words), and a language model that takes audio gives none. It is never offered as a speech model; where its audio
     shows, it is shown apart, and says why it isn't used.
   Live, a local runtime's two models: one says vision, audio, tools and thinking, the other vision, tools and
   thinking; the curated list and a family's tags say the same from the library. Closed: what a runtime holds carries
   each model's list as the runtime words it, and a server that can't say says nothing; a listing's word on a Claude
   model spares the request.
24. **Each layer its own models** (customization). Done; supersedes fold 22's one list. Settings set models up for the
   layer Setup picks them for: language (deciding), vision (seeing), speech (hearing), a section each with the same
   management: where it runs, its key, the catalog's lists and search, a test (`AddModel`, the add flow, used by the
   language and vision sections; `ModelBrowser` takes the kind). A vision model need not be a language model too.
   - `catalog::Kind` gained `Vision`. Out there a vision model is a language model with vision support: its search is
     the language search held to vision (the search's `sees` and the CLI's `--vision` went: `--kind vision`), its
     recommended models the curated ones with vision, its variants a language model's.
   - Where a model is kept no longer says what it is set up for (a runtime keeps both: `Place::kind` went), so an
     offer names its kind: `ModelSetup::kinds` (a settings file without it reads as language), `Settings::offer`,
     `offers` by kind, `catalog::held(place, kind, ...)`.
   - A model with vision support set up as a language model is set up for vision too (`catalog::kinds_to_offer` asks
     its runtime), and shows in both sections; one set up from the vision section is set up for vision alone. Removing
     a model from one section leaves the other; deleting it from its runtime takes it out of both. A language model
     set up before it said it sees is offered in the vision section, one click away.
   - Setup's vision model picker lists the vision section's models that run where the language model runs, and the
     language model itself; fold 21 lifts the first condition.
   Live: `models --kind vision` lists a local runtime's two models (both have vision support), the vision list of the
   curated models all six, a vision search with no words the library's models with vision. Closed: offers by kind at
   one address and another, out of one list and into the other, a file from before read as language; a vision list
   holding a runtime's models to vision, and listing all of an OpenAI-compatible server's.

Order: 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 21.

Fourth refactor: find, cut, hear. A strong reader (a frontier model reading each whole transcript against the same
profile) and an official play-by-play were set beside VODStudio on three videos: a real-time strategy tournament game
with casters (20 minutes), an interview (94 minutes) and a football broadcast (143 minutes). VODStudio found about
half of what the reader found; the causes were measured before anything was planned (first pass only, the 9B model on
an 8 GB GPU). Each fold as above; a measurement against the reader's picks closes it.

25. **Two picks a window** (selection). Done. The window judge asked for one moment a window, and a window that held
   two lost one to a punchier line: on the tournament game both windows holding the decisive fight picked an
   exclamation beside it. The judge, its schema and Setup already took more (`picks_per_window`); the default is now
   two (`SelectionStrategy::default`). Measured with two: the tournament game's strong moments found went from 4 to 6
   of 7 (the decisive fight among them), every pick still one of the reader's; the interview's from 32 to 38 of 44,
   with the same share of picks on the reader's list (55%) and the same top 20; the broadcast's not at all (its misses
   are plays the model scores under the cut, such as a made field goal at an expected 3.2: a window's second pick
   doesn't reach them). Cost: about twice the output tokens (8.6 s a window instead of about 3). Profiles that set one
   keep it (Setup, Advanced: Picks per window).

26. **The setup starts the clip** (selection, customization). Done. The judge named a setup line for every moment
   (`Verdict::setup_time`) and nothing read it: a cut started `lead_in_s` before the payoff line, `Moment::setup`
   stayed empty, and the interview's clips (11 s median) lost their questions and setups. A moment's length was also
   said twice: the criteria told the model one range and trim cut to another (`TrimRules::min_len_s`-`max_len_s`, 6-25
   s, against the default profile's 3-20). Now the setup stamp picks the window's line shown at it, before the payoff
   (`setup_line`; `Pick::setup_at` is that line's start, `Moment::setup` its text), and the cut starts there when that
   is earlier than the lead-in, held to the longest moment (`trim`'s `setup`). Trim's lengths went, and Setup's
   Shortest cut and Longest cut with them: the criteria's are the cut's (`Lengths`); the shipped profiles' longest
   moment became 25 s, the cut's old longest; a profile file's old trim lengths are ignored. Measured with the engine
   on the logged verdicts (one pick a window), share of the reader's clips covered: interview 20% to 38% (median cut
   11 s to 18 s; 57 of 72 moments start at a setup line), tournament game 49% to 76% (10 s to 21 s), broadcast 60% to
   74% (17 s to 19 s). Most of the interview's moments without a setup line named the payoff line itself; a few had
   stamps that match no line.

27. **Listen again where words are missing** (transcription). Done. whisper.cpp read a 10-minute chunk with each 30-s
   window fed the text before it, and a stretch could come back with no words while the speech went on: the broadcast
   lost a touchdown call this way (16.5 s with nothing after "Second and goal"), and the first broadcast tested lost
   two. Voice activity detection ran on every chunk but only dropped lines. Now a stretch of 10 s or more between
   lines (or at a chunk's ends) holding 3 s or more of detected speech is recognized again on its own, with 5 s either
   side (`cleanup::unheard`; one unbroken span of speech without words found nothing: the detector finds speech in
   bursts), and the words it hears inside the stretch, near detected speech as any line, fill it (`cleanup::within`;
   the chunk's record gives `heard_again`, the log says "N lines heard on a second listen"). The second listen runs
   apart (`Pass::apart`, a decoder state of its own): on the shared state it shifted the random draws whisper.cpp
   falls back to on hard audio, and every later chunk came out different (the broadcast: 3210 lines became 2961, with
   invented ones). Measured on the broadcast: 23 lines added in 5 of 15 chunks (player introductions, the call and
   talk after one touchdown, the missing touchdown call, third-quarter commentary), none lost, 155 more words, about
   2% more time and 65 MB more memory (915 to 980 MB at the peak); the judge then picked the recovered call as a
   touchdown. At a stretch's edge a word can come twice (the second listen times words a little differently), and one
   stretch gave a phrase twice.

Measured and kept as it is:
- The second look (fold 16) over the same first passes: the broadcast's highlights on the reader's list went from 38%
  to 62% (5 of 9 replays set aside, one real play with them); the tournament game and the interview gained nothing
  (the interview's top 20: 8 good against 9). It stays optional; it pays where plays are shown again.
- The describer already reads the profile's description of the video; the 9B still misread the game's graphics
  (another game's name, another faction): the model's limit, not the prompt's.
- Not planned yet: a comparative pass over the shortlist (the interview's top 20 holds 13 of the reader's clips);
  titles that claim more than the lines say (an outcome the booth only supposed).

Order: 25, 26, 27.

## Copy

Technical writing: name the file, setting or value; no "this" or "that" without a referent; no colloquial phrasing;
no "the" unless grammar needs it; no value the user can change written into text.

## Roadmap

- Review: keep, reject, nudge cuts, re-rank; export the reviewed list.
- Further timeline formats: FCPXML (Final Cut Pro; Resolve imports it too), CMX 3600 EDL (Avid, Vegas; markers
  limited), OpenTimelineIO.
- Review clips: one rendered file per moment with handles. Montage preview render.
- Generated bumpers: a test card with a tone at a frequency with a whole number of cycles per frame (1020 Hz at 60
  fps = 17 cycles), so trimming on any frame lands on a zero crossing; PCM audio, because AAC's priming delay
  shifts the phase.
- Speaker diarization (none yet; names come from context).

## Open decisions

- A provider that watches a whole video itself. As the providers' documents stand in December 2026: Claude takes still
  images, not video; Gemini takes a whole video (2 GB a file, one to three hours a request, a frame a second with the
  sound, about 100 tokens a second at low resolution); OpenAI reads video with one model, through a tool by which the
  model asks for the parts it wants; local runtimes take images, and some servers sample a video's frames themselves.
  Frames as images reach all of them (folds 20 and 21). A provider watching the video would be a watcher of its own,
  later: it uploads the video and its times are the model's, against two rules of this document.

- Claude live: the adapter is tested against a mock of the API only; one paid run confirms it (and whether a
  judge wants lower `effort`, which not every model takes).
- `ChunkReader` (6b): measured against the answer key with a large-context model in fold 8 before it's offered in
  the app.

- ffmpeg: bundle a build or require an installed one.
