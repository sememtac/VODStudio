// Typed calls into the engine (app/src-tauri/src/main.rs). The types are generated from the Rust ones (ts-rs, in
// ./bindings): `cargo test` regenerates them, so they can't drift from what the engine sends.
import { Channel, convertFileSrc, invoke } from "@tauri-apps/api/core";
import type { AppInfo } from "./bindings/AppInfo";
import type { Asks } from "./bindings/Asks";
import type { Criteria } from "./bindings/Criteria";
import type { FitInfo } from "./bindings/FitInfo";
import type { JobEvent } from "./bindings/JobEvent";
import type { ApiKey } from "./bindings/ApiKey";
import type { KeySource } from "./bindings/KeySource";
import type { LogRecord } from "./bindings/LogRecord";
import type { Memory } from "./bindings/Memory";
import type { ModelTest } from "./bindings/ModelTest";
import type { ProbeInfo } from "./bindings/ProbeInfo";
import type { ProviderInfo } from "./bindings/ProviderInfo";
import type { Profile } from "./bindings/Profile";
import type { ProfileList } from "./bindings/ProfileList";
import type { RunOutcome } from "./bindings/RunOutcome";
import type { RunRequest } from "./bindings/RunRequest";
import type { RunSummary } from "./bindings/RunSummary";
import type { Found } from "./bindings/Found";
import type { Held } from "./bindings/Held";
import type { InstallProgress } from "./bindings/InstallProgress";
import type { Kind } from "./bindings/Kind";
import type { Place } from "./bindings/Place";
import type { Source } from "./bindings/Source";
import type { SourceInfo } from "./bindings/SourceInfo";
import type { Settings } from "./bindings/Settings";
import type { SettingsProfiles } from "./bindings/SettingsProfiles";
import type { AboutModel } from "./bindings/AboutModel";
import type { Span } from "./bindings/Span";
import type { Variant } from "./bindings/Variant";
import type { TranscribeOptions } from "./bindings/TranscribeOptions";

export type { AppInfo } from "./bindings/AppInfo";
export type { Asks } from "./bindings/Asks";
export type { Lead } from "./bindings/Lead";
export type { CategoryDef } from "./bindings/CategoryDef";
export type { Criteria } from "./bindings/Criteria";
export type { Fit } from "./bindings/Fit";
export type { JobEvent } from "./bindings/JobEvent";
export type { LoadedModel } from "./bindings/LoadedModel";
export type { ApiKey } from "./bindings/ApiKey";
export type { KeySource } from "./bindings/KeySource";
export type { LogRecord } from "./bindings/LogRecord";
export type { MediaInfo } from "./bindings/MediaInfo";
export type { Memory } from "./bindings/Memory";
export type { ModelRef } from "./bindings/ModelRef";
export type { ModelSetup } from "./bindings/ModelSetup";
export type { Moment } from "./bindings/Moment";
export type { OutputRequest } from "./bindings/OutputRequest";
export type { ProbeInfo } from "./bindings/ProbeInfo";
export type { ProviderInfo } from "./bindings/ProviderInfo";
export type { Profile } from "./bindings/Profile";
export type { ProfileEntry } from "./bindings/ProfileEntry";
export type { ProfileList } from "./bindings/ProfileList";
export type { RecordKind } from "./bindings/RecordKind";
export type { Resources } from "./bindings/Resources";
export type { RunOutcome } from "./bindings/RunOutcome";
export type { RunRequest } from "./bindings/RunRequest";
export type { RunSummary } from "./bindings/RunSummary";
export type { Found } from "./bindings/Found";
export type { Held } from "./bindings/Held";
export type { InstallProgress } from "./bindings/InstallProgress";
export type { Kind } from "./bindings/Kind";
export type { Place } from "./bindings/Place";
export type { Source } from "./bindings/Source";
export type { SourceInfo } from "./bindings/SourceInfo";
export type { Settings } from "./bindings/Settings";
export type { SettingsProfiles } from "./bindings/SettingsProfiles";
export type { AboutModel } from "./bindings/AboutModel";
export type { Span } from "./bindings/Span";
export type { Variant } from "./bindings/Variant";
export type { Stage } from "./bindings/Stage";

export const api = {
  appInfo: () => invoke<AppInfo>("app_info"),
  profiles: () => invoke<ProfileList<Profile>>("profiles"),
  saveProfile: (id: string | null, profile: Profile) => invoke<string>("save_profile", { id, profile }),
  /** VODStudio's default profile as shipped: where a new one starts. */
  defaultProfile: () => invoke<Profile>("default_profile"),
  /** The settings profiles and the one in use. */
  settingsProfiles: () => invoke<SettingsProfiles>("settings_profiles"),
  saveSettings: (id: string | null, settings: Settings) => invoke<string>("save_settings", { id, settings }),
  deleteSettings: (id: string) => invoke<void>("delete_settings", { id }),
  useSettings: (id: string) => invoke<void>("use_settings", { id }),
  /** `request` with what the settings in use decide filled in, as a run gets it. */
  withSettings: (request: RunRequest) => invoke<RunRequest>("with_settings", { request }),
  /** VODStudio's default settings: where new ones start. */
  defaultSettings: () => invoke<Settings>("default_settings"),
  deleteProfile: (id: string) => invoke<void>("delete_profile", { id }),
  /** The curated models of a kind, each with whether it fits this PC. */
  catalogRecommended: (kind: Kind) => invoke<Variant[]>("catalog_recommended", { kind }),
  /** Where a search for models of a kind looks, in the order its results come, each with the site it names. */
  catalogSources: (kind: Kind) => invoke<SourceInfo[]>("catalog_sources", { kind }),
  /** What a search finds in `source`, or every source of the kind (null): Ollama's library, then Hugging Face, for
   *  language and vision models (known uploaders first; vision: those with vision support, the query may be empty);
   *  the official files, then fine-tunes, for speech models. */
  catalogSearch: (kind: Kind, query: string, source: Source | null) =>
    invoke<Found[]>("catalog_search", { kind, query, source }),
  /** A found model's variants, each with its size and fit. */
  catalogVariants: (kind: Kind, name: string) => invoke<Variant[]>("catalog_variants", { kind, name }),
  /** The models of `kind` this PC keeps at `place`, each with whether the settings in use offer it as one: what a
   *  runtime has at its address, or the speech models folder's and the speech models offered before they're
   *  downloaded. */
  catalogHeld: (place: Place, kind: Kind) => invoke<Held[]>("catalog_held", { place, kind }),
  /** Installs a model at `place` (into a runtime, or a speech file), from `kind`'s list; `onProgress` gets its steps. */
  catalogInstall(place: Place, kind: Kind, id: string, onProgress: (p: InstallProgress) => void) {
    const channel = new Channel<InstallProgress>();
    channel.onmessage = onProgress;
    return invoke<void>("catalog_install", { place, kind, id, onProgress: channel });
  },
  catalogCancel: (kind: Kind) => invoke<void>("catalog_cancel", { kind }),
  /** Deletes a model from `place` and takes it out of the settings in use; whether it was there. */
  catalogDelete: (place: Place, id: string) => invoke<boolean>("catalog_delete", { place, id }),
  /** Offers a model kept at `place` in Setup as a model of `kind`, or stops offering it as one (a language model with
   *  vision support is offered as a vision model too). */
  catalogOffer: (place: Place, kind: Kind, id: string, on: boolean, size: number | null) =>
    invoke<void>("catalog_offer", { place, kind, id, on, size }),
  /** Opens a model's page in the browser. */
  openUrl: (url: string) => invoke<void>("open_url", { url }),
  probe: (path: string) => invoke<ProbeInfo>("probe", { path }),
  /** Where a run's results would go: a folder named after the job (`name`), or after the VOD. */
  outputDir: (vod: string, name: string | null, base: string | null, segment: Span | null) =>
    invoke<string>("output_dir", { vod, name, base, segment }),
  /** Where a picker starts for `path`: the path when it's there, else the nearest folder above it that is. */
  pickerStart: (path: string) => invoke<string | null>("picker_start", { path }),
  /** The results an earlier run left in an output folder. */
  previousResults: (dir: string) => invoke<RunSummary | null>("previous_results", { dir }),
  reusedTranscript: (
    vod: string,
    name: string | null,
    base: string | null,
    segment: Span | null,
    speech: TranscribeOptions,
  ) => invoke<string | null>("reused_transcript", { vod, name, base, segment, speech }),
  resources: (modelBytes: number | null) => invoke<FitInfo>("resources", { modelBytes }),
  memory: (provider: string, baseUrl: string | null) => invoke<Memory>("memory", { provider, baseUrl }),
  unloadModel: (provider: string, baseUrl: string | null, model: string) =>
    invoke<boolean>("unload_model", { provider, baseUrl, model }),
  testModel: (provider: string, baseUrl: string | null, model: string) =>
    invoke<ModelTest>("test_model", { provider, baseUrl, model }),
  /** What a run of a profile asks of its models over `seconds` of video, before any second look. */
  asks: (profile: Profile, seconds: number) => invoke<Asks>("run_asks", { profile, seconds }),
  /** What a model can do, as its runtime says (asked for nothing), and whether it runs on this machine. */
  aboutModel: (provider: string, baseUrl: string | null, model: string) =>
    invoke<AboutModel>("about_model", { provider, baseUrl, model }),
  exportLog: (to: string, records: LogRecord[]) => invoke<void>("export_log", { to, records }),
  systemPrompt: (criteria: Criteria) => invoke<string>("system_prompt", { criteria }),
  /** A provider's API key (`baseUrl`: the server, for one VODStudio doesn't know): where it would be kept (none: a
   *  server on this machine takes none) and where it comes from now. */
  apiKey: (provider: string, baseUrl: string | null) => invoke<ApiKey>("api_key", { provider, baseUrl }),
  /** Stores it in the OS keychain (it goes nowhere else). */
  setApiKey: (provider: string, baseUrl: string | null, key: string) =>
    invoke<void>("set_api_key", { provider, baseUrl, key }),
  deleteApiKey: (provider: string, baseUrl: string | null) => invoke<void>("delete_api_key", { provider, baseUrl }),
  /** What keeps a run from starting, a sentence each (none: it can start). */
  validate: (request: RunRequest) => invoke<string[]>("validate", { request }),
  startRun(request: RunRequest, onEvent: (e: JobEvent) => void) {
    const channel = new Channel<JobEvent>();
    channel.onmessage = onEvent;
    return invoke<RunOutcome>("start_run", { request, onEvent: channel });
  },
  cancelRun: () => invoke<void>("cancel_run"),
  loadResults: (path: string) => invoke<RunOutcome>("load_results", { path }),
  openPath: (path: string, reveal = false) => invoke<void>("open_path", { path, reveal }),
};

/** A URL the window can stream a local media file from (the backend allows the VOD when it's probed). */
export const mediaUrl = (path: string) => convertFileSrc(path);
