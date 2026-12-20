// Typed calls into the engine (app/src-tauri/src/main.rs). The types mirror vodstudio-core's serde output, so field
// names stay snake_case.
import { Channel, convertFileSrc, invoke } from "@tauri-apps/api/core";

export type Stage =
  | "probe"
  | "download"
  | "extract_audio"
  | "transcribe"
  | "signals"
  | "select"
  | "ground"
  | "rank"
  | "trim"
  | "export";

export type JobEvent =
  | { event: "log"; line: string }
  | { event: "stage_started"; stage: Stage }
  | { event: "progress"; stage: Stage; fraction: number; detail?: string }
  | { event: "stage_finished"; stage: Stage }
  | { event: "note"; message: string }
  | { event: "detail"; stage: Stage; message: string }
  | { event: "heard"; start: number; text: string }
  | { event: "failed"; stage: Stage; message: string }
  | { event: "done" };

export interface CategoryDef {
  id: string;
  label: string;
  description: string;
  /** Highlights are ranked first and make the montage; the other categories are found for review. */
  highlight: boolean;
}

export interface Criteria {
  id: string;
  name: string;
  description: string;
  context: string;
  min_length_s: number;
  max_length_s: number;
  categories: CategoryDef[];
  include: string[];
  exclude: string[];
  scoring: string;
  signals: { loudness: number };
  custom_prompt: string | null;
}

export interface FrameRate {
  num: number;
  den: number;
}

export interface MediaInfo {
  path: string;
  duration_s: number;
  video: { codec: string; width: number; height: number; frame_rate: FrameRate; start_s: number } | null;
  audio: { codec: string; sample_rate: number; channels: number; start_s: number } | null;
  audio_streams: number;
}

export interface TranscribeOptions {
  model: string;
  language: string | null;
  vocabulary: string[];
  use_gpu: boolean;
}

export interface ModelRef {
  provider: string;
  model: string;
}

export interface ModelInfo {
  id: string;
  size_bytes: number | null;
  context_tokens: number | null;
  local: boolean;
}

export interface Span {
  start: number;
  end: number;
}

export interface Moment {
  rank: number;
  title: string;
  category: string;
  pieces: Span[];
  quote: string;
  quote_span: Span | null;
  setup: string;
  payoff: string;
  score: number;
  highlight: boolean;
  found_by: ModelRef;
  review: string;
}

export type SelectionStrategy =
  | { kind: "window_judge"; window_s: number; hop_s: number; picks_per_window: number }
  | { kind: "chunk_reader"; chunk_tokens: number; overlap_s: number };

export interface RankOptions {
  min_score: number;
  dedupe_s: number;
}

export interface TrimRules {
  lead_in_s: number;
  tail_s: number;
  min_len_s: number;
  max_len_s: number;
  snap_in_s: [number, number];
  snap_out_s: [number, number];
}

export type BumperSource = { kind: "none" } | { kind: "file"; path: string };

export interface BumperSettings {
  source: BumperSource;
  length_s: number;
  at_ends: boolean;
}

export type OutputRequest =
  | { tier: "montage"; target_s: number; format: "fcp7_xml"; bumper: BumperSettings; preview_render: boolean }
  | { tier: "selects"; format: "fcp7_xml"; gap_s: number }
  | { tier: "text"; format: "markdown" | "csv" | "json" }
  | { tier: "transcript"; format: "srt" | "vtt" | "txt" | "json" };

export interface RunRequest {
  vod: string;
  output_base: string | null;
  criteria: Criteria;
  model: ModelRef;
  base_url: string | null;
  strategy: SelectionStrategy;
  transcript: string | null;
  /** Only this part of the VOD (VOD time); null = all of it. */
  segment: Span | null;
  speech: TranscribeOptions;
  models_dir: string | null;
  outputs: OutputRequest[];
  rank: RankOptions;
  trim: TrimRules;
  temperature: number;
}

export interface SelectionReport {
  windows: number;
  failed_windows: number;
  verdicts: number;
  candidates: number;
  grounded: number;
  moments: number;
  input_tokens: number;
  output_tokens: number;
  context_tokens: number;
  /** Verdicts dropped because their quote isn't in the transcript. */
  ungrounded: { window: number; score: number; category: string; payoff_line: string }[];
}

export interface RunSummary {
  vodstudio: string;
  finished_unix: number;
  vod: string;
  output_dir: string;
  work_dir: string;
  media: MediaInfo;
  transcript: { model: string; segments: number; words: number };
  criteria: Criteria;
  model: ModelRef;
  strategy: SelectionStrategy;
  selection: SelectionReport;
  moments: number;
  montage: { moments: number; airtime_s: number } | null;
  outputs: string[];
  stages: { stage: Stage; seconds: number }[];
  /** The settings, as a request that repeats the run (absent in older reports). */
  request: RunRequest | null;
  /** The job file it's saved in. */
  job_file: string | null;
}

export interface RunOutcome {
  summary: RunSummary;
  moments: Moment[];
  /** The job file the results are saved in (none for results from before job files). */
  job_file: string | null;
  /** Every run's log, a line each. */
  log: string[];
}

export interface SpeechModel {
  id: string;
  size: number;
  installed: boolean;
}

export interface AppInfo {
  version: string;
  presets: Criteria[];
  whisper: boolean;
  gpu: boolean;
  default_speech: TranscribeOptions;
  models_dir: string;
}

export interface ProbeInfo {
  media: MediaInfo;
  playable: boolean;
  output_dir: string;
  previous: RunSummary | null;
}

export interface Resources {
  ram_total_mb: number;
  ram_available_mb: number;
  gpus: { name: string; total_mb: number; used_mb: number }[];
}

export type Fit = { fit: "gpu" } | { fit: "split"; ram_mb: number } | { fit: "too_big"; short_mb: number };

/** A model a local runtime holds in memory. */
export interface LoadedModel {
  id: string;
  size_bytes: number;
  vram_bytes: number;
  context_tokens: number | null;
}

export interface Memory {
  resources: Resources;
  /** What VODStudio itself holds (the speech model runs inside it). */
  app_mb: number | null;
  loaded: LoadedModel[];
  loaded_error: string | null;
}

export const api = {
  appInfo: () => invoke<AppInfo>("app_info"),
  speechModels: (modelsDir: string | null) => invoke<SpeechModel[]>("speech_models", { modelsDir }),
  probe: (path: string) => invoke<ProbeInfo>("probe", { path }),
  outputDir: (vod: string, base: string | null, segment: Span | null) =>
    invoke<string>("output_dir", { vod, base, segment }),
  reusedTranscript: (vod: string, base: string | null, segment: Span | null) =>
    invoke<string | null>("reused_transcript", { vod, base, segment }),
  listModels: (provider: string, baseUrl: string | null) => invoke<ModelInfo[]>("list_models", { provider, baseUrl }),
  resources: (modelBytes: number | null) =>
    invoke<{ resources: Resources; fit: Fit | null }>("resources", { modelBytes }),
  memory: (provider: string, baseUrl: string | null) => invoke<Memory>("memory", { provider, baseUrl }),
  unloadModel: (provider: string, baseUrl: string | null, model: string) =>
    invoke<boolean>("unload_model", { provider, baseUrl, model }),
  testModel: (provider: string, baseUrl: string | null, model: string) =>
    invoke<{ seconds: number; reply: string }>("test_model", { provider, baseUrl, model }),
  exportLog: (to: string, lines: string[]) => invoke<void>("export_log", { to, lines }),
  systemPrompt: (criteria: Criteria) => invoke<string>("system_prompt", { criteria }),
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

/** Whether the window's video element plays this file (same rule as the backend's `playable`). */
export function playable(media: MediaInfo): boolean {
  const ext = media.path.split(".").pop()?.toLowerCase() ?? "";
  const container = ["mp4", "m4v", "mov", "webm", "mkv"].includes(ext);
  return container && ["h264", "vp8", "vp9", "av1"].includes(media.video?.codec ?? "");
}
