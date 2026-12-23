// No console window on Windows, in any build: what a run does is in its log, in the app.
#![windows_subsystem = "windows"]

//! The desktop app: a window over the engine. Every command is a thin call into `vodstudio-core`; the screens live
//! in `app/ui` (Svelte).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::Serialize;
use tauri::ipc::Channel;
use tauri::{Manager, State, WebviewUrl, WebviewWindowBuilder};
use tauri_plugin_opener::OpenerExt;
use vodstudio_core::cancel::CancelToken;
use vodstudio_core::catalog::{self, Found, Kind, Source, Variant};
use vodstudio_core::criteria::Criteria;
use vodstudio_core::jobfile::JobFile;
use vodstudio_core::llm::keys::{self, KeySource};
use vodstudio_core::llm::{self, InstallProgress, LlmProvider, LoadedModel, ModelInfo, ModelRef, ProviderConfig};
use vodstudio_core::logging::{self, LogRecord};
use vodstudio_core::media::{MediaInfo, MediaTools};
use vodstudio_core::models;
use vodstudio_core::moments::{Moment, Span};
use vodstudio_core::pipeline::{self, Events, JobEvent, Project, RunRequest, RunSummary};
use vodstudio_core::profile::Profile;
use vodstudio_core::resources::{self, Fit, Resources};
use vodstudio_core::settings::{self, ModelSetup, Settings};
use vodstudio_core::store::{self, ProfileList, Stored};
use vodstudio_core::transcript::TranscribeOptions;

/// The error text a screen shows: the error and its causes.
fn message(e: &dyn std::error::Error) -> String {
    let mut text = e.to_string();
    let mut source = e.source();
    while let Some(s) = source {
        text.push_str(": ");
        text.push_str(&s.to_string());
        source = s.source();
    }
    text
}

#[derive(Serialize, ts_rs::TS)]
#[ts(export)]
struct SpeechModel {
    id: String,
    size: u64,
    installed: bool,
    /// Setup offers it: the settings in use set it up.
    set_up: bool,
    /// What it suits, in a few words.
    note: String,
}

#[derive(Serialize, ts_rs::TS)]
#[ts(export)]
struct AppInfo {
    version: &'static str,
    /// Built with whisper.cpp (can transcribe) / with CUDA (on the GPU).
    whisper: bool,
    gpu: bool,
    default_speech: TranscribeOptions,
    /// Where speech models go unless the user picks a folder.
    models_dir: PathBuf,
    /// Where the user's profiles are.
    profiles_dir: PathBuf,
}

#[tauri::command]
fn app_info() -> AppInfo {
    AppInfo {
        version: vodstudio_core::VERSION,
        whisper: cfg!(feature = "whisper"),
        gpu: cfg!(feature = "cuda"),
        default_speech: TranscribeOptions::default(),
        models_dir: models::models_dir(),
        profiles_dir: store::dir::<Profile>(),
    }
}

/// VODStudio's profiles and the user's, read again each time (saving one changes the list).
#[tauri::command]
fn profiles() -> ProfileList<Profile> {
    store::list(&store::dir::<Profile>())
}

/// Saves `profile` as the user's: over `id` (for a shipped id, as the user's changes to it), or as a new one.
/// Returns its id.
#[tauri::command]
fn save_profile(id: Option<String>, profile: Profile) -> Result<String, String> {
    store::save(&store::dir::<Profile>(), id.as_deref(), &profile).map_err(|e| message(&e))
}

/// VODStudio's own default profile, as shipped (the user's changes to it aside): where a new profile starts.
#[tauri::command]
fn default_profile() -> Profile {
    Profile::default()
}

/// The settings profiles, read again each time, and the one in use.
#[derive(Serialize, ts_rs::TS)]
#[ts(export)]
struct SettingsProfiles {
    /// The id of the one in use.
    in_use: String,
    list: ProfileList<Settings>,
}

#[tauri::command]
fn settings_profiles() -> SettingsProfiles {
    let data = store::data_dir();
    SettingsProfiles { in_use: settings::active_id(&data), list: store::list(&data.join(Settings::FOLDER)) }
}

/// Saves `settings` as the user's: over `id` (for a shipped id, as the user's changes to it), or as new ones.
/// Returns their id.
#[tauri::command]
fn save_settings(id: Option<String>, settings: Settings) -> Result<String, String> {
    store::save(&store::dir::<Settings>(), id.as_deref(), &settings).map_err(|e| message(&e))
}

/// Deletes the user's settings profile `id` (for a shipped id, their changes to it).
#[tauri::command]
fn delete_settings(id: String) -> Result<(), String> {
    store::delete::<Settings>(&store::dir::<Settings>(), &id).map_err(|e| message(&e))
}

/// Makes settings profile `id` the one in use.
#[tauri::command]
fn use_settings(id: String) -> Result<(), String> {
    settings::set_active(&store::data_dir(), &id).map_err(|e| message(&e))
}

/// `request` with what the settings in use decide filled in, as a run gets it: what the Run screen shows.
#[tauri::command]
fn with_settings(mut request: RunRequest) -> RunRequest {
    settings::active(&store::data_dir()).apply(&mut request);
    request
}

/// VODStudio's default settings: where new ones start.
#[tauri::command]
fn default_settings() -> Settings {
    Settings::default()
}

/// Deletes the user's profile `id` (for a shipped id, their changes to it).
#[tauri::command]
fn delete_profile(id: String) -> Result<(), String> {
    store::delete::<Profile>(&store::dir::<Profile>(), &id).map_err(|e| message(&e))
}

/// The speech models: the official files (which are downloaded to the speech models folder of the settings in use)
/// and the fine-tunes there, with which Setup offers.
#[tauri::command]
fn speech_models() -> Vec<SpeechModel> {
    let speech = settings::active(&store::data_dir()).speech;
    let (dir, offered) = (speech.dir(), speech.offered());
    let on_disk = models::on_disk(&dir);
    let official = models::WHISPER_MODELS.iter().map(|m| SpeechModel {
        id: m.id.into(),
        size: m.size,
        installed: on_disk.iter().any(|d| d.id == m.id),
        set_up: offered.iter().any(|id| id == m.id),
        note: m.note(),
    });
    let fine_tunes = on_disk.iter().filter(|d| models::FineTune::parse(&d.id).is_some()).map(|d| SpeechModel {
        id: d.id.clone(),
        size: d.size,
        installed: true,
        set_up: offered.contains(&d.id),
        note: d.note.clone(),
    });
    official.chain(fine_tunes).collect()
}

/// A model on this PC, for the model browser: one of Ollama's, or a speech file in the folder of the settings in use.
#[derive(Serialize, ts_rs::TS)]
#[ts(export)]
struct Installed {
    id: String,
    size: Option<u64>,
    /// Parameters and quantization (language), what it suits (speech).
    about: String,
    /// Setup offers it: the settings in use set it up.
    offered: bool,
}

/// What's on this PC of `kind`: Ollama's models at `base_url`, or the speech files.
#[tauri::command]
async fn catalog_installed(kind: Kind, base_url: Option<String>) -> Result<Vec<Installed>, String> {
    let settings = settings::active(&store::data_dir());
    Ok(match kind {
        Kind::Language => {
            let models = connect("ollama", base_url.as_deref())?.list_models().await.map_err(|e| message(&e))?;
            models
                .into_iter()
                .map(|m| {
                    let model = ModelRef { provider: "ollama".into(), model: m.id.clone() };
                    let about: Vec<String> = [m.parameters, m.quantization].into_iter().flatten().collect();
                    Installed {
                        offered: settings.model(&model).is_some(),
                        id: m.id,
                        size: m.size_bytes,
                        about: about.join(" · "),
                    }
                })
                .collect()
        }
        Kind::Speech => {
            let (dir, offered) = (settings.speech.dir(), settings.speech.offered());
            models::on_disk(&dir)
                .into_iter()
                .map(|m| Installed { offered: offered.contains(&m.id), id: m.id, size: Some(m.size), about: m.note })
                .collect()
        }
    })
}

/// The curated models of `kind`, each with whether it fits this PC.
#[tauri::command]
async fn catalog_recommended(kind: Kind) -> Vec<Variant> {
    catalog::recommended(kind, &read_resources().await)
}

/// Where a search for models of `kind` looks, in the order its results come.
#[tauri::command]
fn catalog_sources(kind: Kind) -> Vec<Source> {
    catalog::sources(kind).to_vec()
}

/// What a search for `query` finds in `source`, or every source of the kind: language models in Ollama's library,
/// then on Hugging Face (known uploaders first); speech models among the official families, then fine-tunes.
#[tauri::command]
async fn catalog_search(kind: Kind, query: String, source: Option<Source>) -> Result<Vec<Found>, String> {
    catalog::search(kind, &query, source).await.map_err(|e| message(&e))
}

/// A found model's variants, each with its size and whether it fits this PC.
#[tauri::command]
async fn catalog_variants(kind: Kind, name: String) -> Result<Vec<Variant>, String> {
    let pc = read_resources().await;
    catalog::variants(kind, &name, &pc).await.map_err(|e| message(&e))
}

/// The model installing of each kind, which Cancel stops: one at a time per kind, so a speech download and an
/// Ollama one don't wait for each other.
#[derive(Default)]
struct Installs {
    language: Mutex<Option<CancelToken>>,
    speech: Mutex<Option<CancelToken>>,
}

impl Installs {
    fn slot(&self, kind: Kind) -> &Mutex<Option<CancelToken>> {
        match kind {
            Kind::Language => &self.language,
            Kind::Speech => &self.speech,
        }
    }
}

/// Installs model `id` of `kind`: into Ollama at `base_url`, or a speech file into the folder of the settings in use
/// (voice activity detection's comes along), checked against its SHA-256. `on_progress` gets its steps, a message
/// when the step or the percent changes.
#[tauri::command]
async fn catalog_install(
    kind: Kind,
    id: String,
    base_url: Option<String>,
    on_progress: Channel<InstallProgress>,
    state: State<'_, Installs>,
) -> Result<(), String> {
    let cancel = CancelToken::new();
    {
        let mut under_way = state.slot(kind).lock().unwrap();
        if under_way.is_some() {
            return Err("A model of this kind is installing already.".into());
        }
        *under_way = Some(cancel.clone());
    }
    let seen = Mutex::new((String::new(), -1));
    let report = |p: InstallProgress| {
        let percent = match (p.completed, p.total) {
            (Some(done), Some(total)) if total > 0 => (done * 100 / total) as i64,
            _ => -1,
        };
        let mut last = seen.lock().unwrap();
        if last.0 != p.status || last.1 != percent {
            *last = (p.status.clone(), percent);
            let _ = on_progress.send(p);
        }
    };
    let result = install(kind, &id, base_url.as_deref(), &report, &cancel).await;
    *state.slot(kind).lock().unwrap() = None;
    result
}

async fn install(
    kind: Kind,
    id: &str,
    base_url: Option<&str>,
    report: &(dyn Fn(InstallProgress) + Send + Sync),
    cancel: &CancelToken,
) -> Result<(), String> {
    match kind {
        Kind::Language => connect("ollama", base_url)?.pull(id, report, cancel).await.map_err(|e| message(&e)),
        Kind::Speech => {
            let model = models::SpeechFile::parse(id).map_err(|e| message(&e))?;
            let dir = settings::active(&store::data_dir()).speech.dir();
            let progress = |done: u64, total: u64| {
                report(InstallProgress { status: "downloading".into(), completed: Some(done), total: Some(total) })
            };
            catalog::install_speech(&dir, &model, &progress, cancel).await.map_err(|e| message(&e))?;
            Ok(())
        }
    }
}

/// Stops the install of `kind` under way.
#[tauri::command]
fn catalog_cancel(kind: Kind, state: State<'_, Installs>) {
    if let Some(token) = state.slot(kind).lock().unwrap().as_ref() {
        token.cancel();
    }
}

/// Takes a deleted model out of the settings in use, so Setup stops offering it.
fn forget(change: impl FnOnce(&mut Settings) -> bool) -> Result<(), String> {
    let data = store::data_dir();
    settings::update(&data, &settings::active_id(&data), change).map_err(|e| message(&e))
}

/// Deletes model `id` of `kind`, from Ollama at `base_url` or the speech file, and takes it out of the settings in
/// use; whether it was there.
#[tauri::command]
async fn catalog_delete(kind: Kind, id: String, base_url: Option<String>) -> Result<bool, String> {
    match kind {
        Kind::Language => {
            let was_there = connect("ollama", base_url.as_deref())?.delete(&id).await.map_err(|e| message(&e))?;
            forget(|s| s.forget_model(&ModelRef { provider: "ollama".into(), model: id }))?;
            Ok(was_there)
        }
        Kind::Speech => {
            let model = models::SpeechFile::parse(&id).map_err(|e| message(&e))?;
            let dir = settings::active(&store::data_dir()).speech.dir();
            let was_there = model.delete(&dir).map_err(|e| message(&e))?;
            forget(|s| s.speech.forget(&id))?;
            Ok(was_there)
        }
    }
}

/// Offers model `id` of `kind` in Setup, or stops offering it: a language model with where it runs (`base_url`) and
/// its size; a speech model added to, or taken out of, the ones offered now.
#[tauri::command]
fn catalog_offer(kind: Kind, id: String, on: bool, base_url: Option<String>, size: Option<u64>) -> Result<(), String> {
    let data = store::data_dir();
    let change = |s: &mut Settings| {
        match kind {
            Kind::Language => {
                let model = ModelRef { provider: "ollama".into(), model: id };
                s.forget_model(&model);
                if on {
                    s.models.push(ModelSetup { model, base_url, size_bytes: size });
                }
            }
            Kind::Speech => s.speech.offer(&id, on),
        }
        true
    };
    settings::update(&data, &settings::active_id(&data), change).map_err(|e| message(&e))
}

/// Opens a model's page, on a site the catalog lists models from, in the browser.
#[tauri::command]
fn open_url(app: tauri::AppHandle, url: String) -> Result<(), String> {
    if !["https://huggingface.co/", "https://ollama.com/"].iter().any(|site| url.starts_with(site)) {
        return Err(format!("not a model page: {url}"));
    }
    app.opener().open_url(url, None::<&str>).map_err(|e| e.to_string())
}

/// This PC's memory and GPUs (`nvidia-smi` runs in the background).
async fn read_resources() -> Resources {
    let none = || Resources { ram_total_mb: 0, ram_available_mb: 0, gpus: vec![] };
    tauri::async_runtime::spawn_blocking(Resources::read).await.unwrap_or_else(|_| none())
}

#[derive(Serialize, ts_rs::TS)]
#[ts(export)]
struct ProbeInfo {
    media: MediaInfo,
    /// Whether the window can play it (for previews); editors play everything ffmpeg reads.
    playable: bool,
    /// The output folder next to the VOD.
    output_dir: PathBuf,
}

/// Containers and codecs the webview's `<video>` plays.
fn playable(media: &MediaInfo) -> bool {
    let ext = media.path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    let container = matches!(ext.as_str(), "mp4" | "m4v" | "mov" | "webm" | "mkv");
    let codec = media.video.as_ref().is_some_and(|v| matches!(v.codec.as_str(), "h264" | "vp8" | "vp9" | "av1"));
    container && codec
}

#[tauri::command]
async fn probe(app: tauri::AppHandle, path: PathBuf) -> Result<ProbeInfo, String> {
    let file = path.clone();
    let media = tauri::async_runtime::spawn_blocking(move || MediaTools::default().probe(&file))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| message(&e))?;
    // Let the window stream this file for previews (and nothing else from disk).
    let _ = app.asset_protocol_scope().allow_file(&path);
    let output_dir = Project::plan(&path, None, None, None, None).root;
    Ok(ProbeInfo { playable: playable(&media), media, output_dir })
}

/// Where a file or folder picker starts for `path`: the path itself when it's there, else the nearest folder above
/// it that is.
#[tauri::command]
fn picker_start(path: PathBuf) -> Option<PathBuf> {
    path.ancestors().find(|p| !p.as_os_str().is_empty() && p.exists()).map(Path::to_path_buf)
}

/// Where a run's results would go: a folder named after the job, or after the VOD (a segment of it gets its own).
#[tauri::command]
fn output_dir(vod: PathBuf, name: Option<String>, base: Option<PathBuf>, segment: Option<Span>) -> PathBuf {
    Project::plan(&vod, name.as_deref(), base.as_deref().filter(|b| !b.as_os_str().is_empty()), None, segment).root
}

/// The results an earlier run left in an output folder.
#[tauri::command]
fn previous_results(dir: PathBuf) -> Option<RunSummary> {
    pipeline::load_results(&dir).ok().and_then(|job| job.summary)
}

fn connect(provider: &str, base_url: Option<&str>) -> Result<Box<dyn LlmProvider>, String> {
    let config = ProviderConfig::resolve(provider, base_url).map_err(|e| message(&e))?;
    config.connect(None).map_err(|e| message(&e))
}

/// The transcript an earlier run left that the next run reuses instead of transcribing again: in the output
/// folder's `Work/`, or in the VOD's own folder.
#[tauri::command]
fn reused_transcript(
    vod: PathBuf,
    name: Option<String>,
    base: Option<PathBuf>,
    segment: Option<Span>,
    speech: TranscribeOptions,
) -> Option<PathBuf> {
    let base = base.filter(|b| !b.as_os_str().is_empty());
    let project = Project::plan(&vod, name.as_deref(), base.as_deref(), None, segment);
    pipeline::reusable_transcript(&project, &speech, base.as_deref(), None)
}

/// The models a provider offers: the connection test.
#[tauri::command]
async fn list_models(provider: String, base_url: Option<String>) -> Result<Vec<ModelInfo>, String> {
    connect(&provider, base_url.as_deref())?.list_models().await.map_err(|e| message(&e))
}

#[derive(Serialize, ts_rs::TS)]
#[ts(export)]
struct Memory {
    resources: Resources,
    /// What this app holds, its speech worker's memory included.
    app_mb: Option<u64>,
    /// The models the provider's runtime has in memory (runtimes that can't say report none).
    loaded: Vec<LoadedModel>,
    /// Why `loaded` is unknown (the runtime isn't running, ...).
    loaded_error: Option<String>,
}

/// The machine's memory now, the app's share of it, and the models the provider holds: the header's monitor, polled.
/// Never fails: what can't be read is left out.
#[tauri::command]
async fn memory(provider: String, base_url: Option<String>) -> Memory {
    let read = || (Resources::read(), resources::vodstudio_memory_mb());
    let (resources, app_mb) = tauri::async_runtime::spawn_blocking(read)
        .await
        .unwrap_or_else(|_| (Resources { ram_total_mb: 0, ram_available_mb: 0, gpus: vec![] }, None));
    let loaded = match connect(&provider, base_url.as_deref()) {
        Ok(p) => p.loaded().await.map_err(|e| message(&e)),
        Err(e) => Err(e),
    };
    let (loaded, loaded_error) = match loaded {
        Ok(models) => (models, None),
        Err(e) => (vec![], Some(e)),
    };
    Memory { resources, app_mb, loaded, loaded_error }
}

/// Asks the provider's runtime to free a model's memory now; `false` when it can't.
#[tauri::command]
async fn unload_model(provider: String, base_url: Option<String>, model: String) -> Result<bool, String> {
    connect(&provider, base_url.as_deref())?.release(&model).await.map_err(|e| message(&e))
}

#[derive(Serialize, ts_rs::TS)]
#[ts(export)]
struct ModelTest {
    seconds: f64,
    reply: String,
}

/// Asks a model a one-line question that needs a structured answer, as a run does: proves it loads and answers
/// (it's loaded into memory if it wasn't).
#[tauri::command]
async fn test_model(provider: String, base_url: Option<String>, model: String) -> Result<ModelTest, String> {
    let provider = connect(&provider, base_url.as_deref())?;
    let started = Instant::now();
    let reply = llm::test_model(provider.as_ref(), &model).await.map_err(|e| message(&e))?;
    Ok(ModelTest { seconds: started.elapsed().as_secs_f64(), reply: reply.value.to_string() })
}

/// Writes log records as text (as `Work/run.log` has them) to a file where the user chose.
#[tauri::command]
fn export_log(to: PathBuf, records: Vec<LogRecord>) -> Result<(), String> {
    std::fs::write(&to, logging::render(&records)).map_err(|e| format!("cannot write {}: {e}", to.display()))
}

#[derive(Serialize, ts_rs::TS)]
#[ts(export)]
struct FitInfo {
    resources: Resources,
    fit: Option<Fit>,
}

/// Free RAM and VRAM, and whether a model of `model_bytes` fits.
#[tauri::command]
async fn resources(model_bytes: Option<u64>) -> FitInfo {
    let resources = read_resources().await;
    let fit = model_bytes.map(|b| resources.fit(b));
    FitInfo { resources, fit }
}

/// A provider's API key: where it's kept (a known API's under its id, another server's under its address; none for
/// a server on this machine, which takes none) and where it comes from now.
#[derive(Serialize, ts_rs::TS)]
#[ts(export)]
struct ApiKey {
    entry: Option<String>,
    source: Option<KeySource>,
}

/// The keychain entry for `provider` at `base_url` (the address matters for a server VODStudio doesn't know).
fn key_entry(provider: &str, base_url: Option<&str>) -> Result<Option<String>, String> {
    ProviderConfig::resolve(provider, base_url).map(|c| c.keychain_entry).map_err(|e| message(&e))
}

/// Where a provider's API key would be kept, and where it comes from: the OS keychain, an environment variable, or
/// nowhere.
#[tauri::command]
fn api_key(provider: String, base_url: Option<String>) -> Result<ApiKey, String> {
    let entry = key_entry(&provider, base_url.as_deref())?;
    let source = match &entry {
        Some(entry) => keys::api_key(entry).map_err(|e| message(&e))?.map(|(_, source)| source),
        None => None,
    };
    Ok(ApiKey { entry, source })
}

/// Stores a provider's API key in the OS keychain (it goes nowhere else).
#[tauri::command]
fn set_api_key(provider: String, base_url: Option<String>, key: String) -> Result<(), String> {
    let entry = key_entry(&provider, base_url.as_deref())?.ok_or("a server on this machine takes no key")?;
    keys::set_api_key(&entry, &key).map_err(|e| message(&e))
}

#[tauri::command]
fn delete_api_key(provider: String, base_url: Option<String>) -> Result<(), String> {
    let entry = key_entry(&provider, base_url.as_deref())?.ok_or("a server on this machine takes no key")?;
    keys::delete_api_key(&entry).map_err(|e| message(&e))
}

/// What keeps a run request from starting, a sentence each (none: it can start), as the engine checks it.
#[tauri::command]
fn validate(request: serde_json::Value) -> Vec<String> {
    match serde_json::from_value::<RunRequest>(request) {
        Ok(mut r) => {
            settings::active(&store::data_dir()).apply(&mut r);
            r.problems()
        }
        Err(e) => vec![format!("A setting is empty or isn't a number ({e}).")],
    }
}

/// The full system prompt the model will get, for the prompt editor.
#[tauri::command]
fn system_prompt(criteria: Criteria) -> String {
    // As a run sends it: tidied first.
    criteria.tidy().system_prompt()
}

#[derive(Serialize, ts_rs::TS)]
#[ts(export)]
struct RunOutcome {
    summary: RunSummary,
    moments: Vec<Moment>,
    /// The job file it's saved in (none for results from before job files), and every run's log records from it.
    job_file: Option<PathBuf>,
    records: Vec<LogRecord>,
    /// Whether the window's player plays the VOD.
    playable: bool,
}

impl RunOutcome {
    fn from_job(job: JobFile, job_file: Option<PathBuf>) -> Result<Self, String> {
        let summary = job.summary.ok_or("No run of this VOD has finished yet")?;
        let job_file = job_file.or_else(|| summary.job_file.clone());
        let playable = playable(&summary.media);
        Ok(Self { summary, moments: job.moments, job_file, records: job.records, playable })
    }
}

/// The running job's cancel token.
#[derive(Default)]
struct RunState {
    cancel: Mutex<Option<CancelToken>>,
}

/// Runs a job to the end, streaming its events to `on_event`. A cancelled run returns the error "cancelled".
#[tauri::command]
async fn start_run(
    mut request: RunRequest,
    on_event: Channel<JobEvent>,
    state: State<'_, RunState>,
) -> Result<RunOutcome, String> {
    // What this installation runs: where the model runs, GPU use, the speech models folder.
    settings::active(&store::data_dir()).apply(&mut request);
    let cancel = CancelToken::new();
    *state.cancel.lock().unwrap() = Some(cancel.clone());
    let events: Events = Arc::new(move |e| {
        let _ = on_event.send(e);
    });
    let result = pipeline::run_request(request, events, cancel).await;
    *state.cancel.lock().unwrap() = None;
    let (summary, _) = result.map_err(|e| message(&e))?;
    // Read back from the job file: the results with every run's records.
    let job_file = summary.job_file.clone().ok_or("run saved no job file")?;
    RunOutcome::from_job(pipeline::load_results(&job_file).map_err(|e| message(&e))?, Some(job_file))
}

#[tauri::command]
fn cancel_run(state: State<'_, RunState>) {
    if let Some(token) = state.cancel.lock().unwrap().as_ref() {
        token.cancel();
    }
}

/// A finished run, from its output folder.
#[tauri::command]
async fn load_results(app: tauri::AppHandle, path: PathBuf) -> Result<RunOutcome, String> {
    let job = pipeline::load_results(&path).map_err(|e| message(&e))?;
    let given = path.extension().is_some_and(|e| e == vodstudio_core::jobfile::EXTENSION).then_some(path);
    let outcome = RunOutcome::from_job(job, given)?;
    let _ = app.asset_protocol_scope().allow_file(&outcome.summary.vod);
    Ok(outcome)
}

/// Opens a folder (or file) in the system's file manager; `reveal` selects it in its folder instead.
#[tauri::command]
fn open_path(app: tauri::AppHandle, path: PathBuf, reveal: bool) -> Result<(), String> {
    let opener = app.opener();
    if reveal {
        opener.reveal_item_in_dir(&path).map_err(|e| e.to_string())
    } else {
        opener.open_path(path.to_string_lossy(), None::<&str>).map_err(|e| e.to_string())
    }
}

/// `VODSTUDIO_DATA_DIR`, when set: where the window keeps its own data (settings, web cache) instead of the OS's
/// per-user app data folder.
fn data_dir() -> Option<PathBuf> {
    std::env::var_os("VODSTUDIO_DATA_DIR").filter(|d| !d.is_empty()).map(PathBuf::from)
}

fn main() {
    // Started as a speech worker: serve the job and go, no window; otherwise transcription runs in workers.
    if let Some(code) = vodstudio_core::speech::worker::host() {
        std::process::exit(code);
    }
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(RunState::default())
        .manage(Installs::default())
        .setup(|app| {
            let mut window = WebviewWindowBuilder::new(app, "main", WebviewUrl::App(Path::new("index.html").into()))
                .title("VODStudio")
                .inner_size(1320.0, 860.0)
                .min_inner_size(1000.0, 680.0);
            if let Some(dir) = data_dir() {
                window = window.data_directory(dir.join("webview"));
            }
            window.build()?;
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            app_info,
            profiles,
            save_profile,
            default_profile,
            settings_profiles,
            save_settings,
            delete_settings,
            use_settings,
            default_settings,
            with_settings,
            delete_profile,
            speech_models,
            catalog_installed,
            catalog_recommended,
            catalog_sources,
            catalog_search,
            catalog_variants,
            catalog_install,
            catalog_cancel,
            catalog_delete,
            catalog_offer,
            open_url,
            probe,
            output_dir,
            previous_results,
            picker_start,
            reused_transcript,
            list_models,
            memory,
            unload_model,
            test_model,
            export_log,
            resources,
            system_prompt,
            validate,
            api_key,
            set_api_key,
            delete_api_key,
            start_run,
            cancel_run,
            load_results,
            open_path,
        ])
        .run(tauri::generate_context!())
        .expect("error while running VODStudio");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pickers_start_at_the_nearest_folder_there() {
        let dir = std::env::temp_dir();
        assert_eq!(picker_start(dir.clone()), Some(dir.clone()));
        assert_eq!(picker_start(dir.join("no such folder").join("deeper")), Some(dir));
    }

    #[test]
    fn previews_only_what_the_webview_plays() {
        let mut media: MediaInfo = serde_json::from_value(serde_json::json!({
            "path": "a.mp4", "duration_s": 10.0, "audio_streams": 1, "audio": null,
            "video": {"codec": "h264", "width": 1920, "height": 1080, "frame_rate": {"num": 60, "den": 1}, "start_s": 0.0}
        }))
        .unwrap();
        assert!(playable(&media));
        media.path = "a.flv".into();
        assert!(!playable(&media));
        media.path = "a.mkv".into();
        media.video.as_mut().unwrap().codec = "hevc".into();
        assert!(!playable(&media));
    }

    #[test]
    fn errors_carry_their_causes() {
        let e = vodstudio_core::Error::Io { path: "x.mp4".into(), source: std::io::ErrorKind::NotFound.into() };
        assert!(message(&e).starts_with("cannot access x.mp4: "));
    }
}
