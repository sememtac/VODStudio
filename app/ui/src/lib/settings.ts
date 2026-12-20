// Everything the user sets up, remembered between launches (the window's local storage), and turned into the
// engine's RunRequest.
import type { AppInfo, Criteria, OutputRequest, RunRequest } from "./api";
import { parseClock } from "./format";

export type Provider = "ollama" | "lmstudio" | "llamacpp" | "custom";

export interface Settings {
  presetId: string;
  /** "About this stream": who's on it, the game, running jokes. */
  context: string;
  minLength: number;
  maxLength: number;
  useCustomPrompt: boolean;
  customPrompt: string;

  provider: Provider;
  /** A different address for the provider (required for "custom"). */
  baseUrl: string;
  model: string;

  transcriptSource: "whisper" | "file";
  transcriptPath: string;
  speechModel: string;
  /** "" = detect. */
  language: string;
  vocabulary: string;
  useGpu: boolean;
  /** "" = the default folder. */
  modelsDir: string;

  montage: boolean;
  montageLength: string;
  bumperPath: string;
  bumperAtEnds: boolean;
  selects: boolean;
  selectsGap: number;
  listMarkdown: boolean;
  listCsv: boolean;
  transcriptSrt: boolean;
  transcriptVtt: boolean;
  transcriptTxt: boolean;
  transcriptJson: boolean;
  /** "" = next to the VOD. */
  outputBase: string;

  windowS: number;
  hopS: number;
  picksPerWindow: number;
  minScore: number;
  dedupeS: number;
  leadIn: number;
  tail: number;
  minCut: number;
  maxCut: number;
  temperature: number;
}

const KEY = "vodstudio.settings.v1";

export function defaults(app: AppInfo): Settings {
  return {
    presetId: "default",
    context: "",
    minLength: 3,
    maxLength: 20,
    useCustomPrompt: false,
    customPrompt: "",
    provider: "ollama",
    baseUrl: "",
    model: "",
    transcriptSource: "whisper",
    transcriptPath: "",
    speechModel: app.default_speech.model,
    language: "",
    vocabulary: "",
    useGpu: true,
    modelsDir: "",
    montage: true,
    montageLength: "5:00",
    bumperPath: "",
    bumperAtEnds: false,
    selects: true,
    selectsGap: 1,
    listMarkdown: true,
    listCsv: false,
    transcriptSrt: true,
    transcriptVtt: false,
    transcriptTxt: false,
    transcriptJson: false,
    outputBase: "",
    windowS: 120,
    hopS: 60,
    picksPerWindow: 1,
    minScore: 3,
    dedupeS: 25,
    leadIn: 6,
    tail: 0.3,
    minCut: 6,
    maxCut: 25,
    temperature: 0.2,
  };
}

export function loadSettings(app: AppInfo): Settings {
  const base = defaults(app);
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? "{}");
    return { ...base, ...saved };
  } catch {
    return base;
  }
}

export function saveSettings(settings: Settings) {
  localStorage.setItem(KEY, JSON.stringify(settings));
}

/** The preset with the user's edits on top. */
export function criteriaFor(settings: Settings, app: AppInfo): Criteria {
  const preset = app.presets.find((p) => p.id === settings.presetId) ?? app.presets[0];
  return {
    ...preset,
    context: settings.context.trim(),
    min_length_s: settings.minLength,
    max_length_s: settings.maxLength,
    custom_prompt: settings.useCustomPrompt && settings.customPrompt.trim() ? settings.customPrompt : null,
  };
}

/** Problems that keep a run from starting. */
export function problems(settings: Settings): string[] {
  const out: string[] = [];
  if (!settings.model) out.push("Pick a model (check the connection to list the installed ones).");
  if (settings.provider === "custom" && !settings.baseUrl.trim()) out.push("Enter the server's address.");
  if (settings.transcriptSource === "file" && !settings.transcriptPath) out.push("Choose the transcript file.");
  if (settings.montage && parseClock(settings.montageLength) === null) out.push("The montage length isn't a time (m:ss).");
  if (settings.minLength >= settings.maxLength) out.push("The shortest moment must be shorter than the longest.");
  if (settings.minCut >= settings.maxCut) out.push("The shortest cut must be shorter than the longest.");
  const anyOutput =
    settings.montage || settings.selects || settings.listMarkdown || settings.listCsv || settings.transcriptSrt ||
    settings.transcriptVtt || settings.transcriptTxt || settings.transcriptJson;
  if (!anyOutput) out.push("Choose at least one output.");
  return out;
}

export function buildRequest(settings: Settings, app: AppInfo, vod: string): RunRequest {
  const outputs: OutputRequest[] = [];
  if (settings.montage) {
    const source = settings.bumperPath ? { kind: "file" as const, path: settings.bumperPath } : { kind: "none" as const };
    outputs.push({
      tier: "montage",
      target_s: parseClock(settings.montageLength) ?? 300,
      format: "fcp7_xml",
      bumper: { source, length_s: 0, at_ends: settings.bumperAtEnds },
      preview_render: false,
    });
  }
  if (settings.selects) outputs.push({ tier: "selects", format: "fcp7_xml", gap_s: settings.selectsGap });
  if (settings.listMarkdown) outputs.push({ tier: "text", format: "markdown" });
  if (settings.listCsv) outputs.push({ tier: "text", format: "csv" });
  const transcripts = [
    ["srt", settings.transcriptSrt],
    ["vtt", settings.transcriptVtt],
    ["txt", settings.transcriptTxt],
    ["json", settings.transcriptJson],
  ] as const;
  for (const [format, on] of transcripts) if (on) outputs.push({ tier: "transcript", format });

  const vocabulary = settings.vocabulary
    .split(",")
    .map((w) => w.trim())
    .filter(Boolean);
  return {
    vod,
    output_base: settings.outputBase || null,
    criteria: criteriaFor(settings, app),
    model: { provider: settings.provider, model: settings.model },
    base_url: settings.baseUrl.trim() || null,
    strategy: {
      kind: "window_judge",
      window_s: settings.windowS,
      hop_s: settings.hopS,
      picks_per_window: settings.picksPerWindow,
    },
    transcript: settings.transcriptSource === "file" ? settings.transcriptPath : null,
    speech: {
      model: settings.speechModel,
      language: settings.language || null,
      vocabulary,
      use_gpu: settings.useGpu,
    },
    models_dir: settings.modelsDir || null,
    outputs,
    rank: { min_score: settings.minScore, dedupe_s: settings.dedupeS },
    trim: {
      lead_in_s: settings.leadIn,
      tail_s: settings.tail,
      min_len_s: settings.minCut,
      max_len_s: settings.maxCut,
      snap_in_s: [0.25, 0.05],
      snap_out_s: [0.05, 0.25],
    },
    temperature: settings.temperature,
  };
}

/** Capitalized words from the stream notes: likely names the recognizer should expect. */
export function namesFrom(text: string): string[] {
  const common = new Set(["The", "A", "An", "And", "Or", "But", "We", "I", "He", "She", "They", "It", "On", "In", "Of"]);
  const found = text.match(/\b[A-Z][\p{L}\d'’-]+/gu) ?? [];
  return [...new Set(found.filter((w) => !common.has(w)))];
}

export interface Recent {
  vod: string;
  outputDir: string;
  moments: number;
  when: number;
}

const RECENT = "vodstudio.recent.v1";

export function recentRuns(): Recent[] {
  try {
    return JSON.parse(localStorage.getItem(RECENT) ?? "[]");
  } catch {
    return [];
  }
}

export function rememberRun(item: Recent) {
  const list = [item, ...recentRuns().filter((r) => r.outputDir !== item.outputDir)].slice(0, 8);
  localStorage.setItem(RECENT, JSON.stringify(list));
}
