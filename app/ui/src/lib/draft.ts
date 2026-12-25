// A run being set up: the profile as edited (the engine's own type, sent as it is) and where its results go,
// remembered between launches in the window's local storage. Also the recent runs.
import type { CategoryDef, OutputRequest, Profile, ProfileEntry, RunRequest } from "./api";


export type Montage = Extract<OutputRequest, { tier: "montage" }>;
export type Selects = Extract<OutputRequest, { tier: "selects" }>;

export interface Draft {
  /** The saved profile it started from; null: none (settings from a job file or from before profiles). */
  profileId: string | null;
  profile: Profile;
  /** "" = next to the VOD. */
  outputBase: string;
}

const KEY = "vodstudio.draft.v1";
/** Settings from before profiles. */
const OLD_KEY = "vodstudio.settings.v2";

export const copy = <T>(value: T): T => JSON.parse(JSON.stringify(value));

export function loadDraft(profiles: ProfileEntry<Profile>[]): Draft {
  const start = profiles.find((e) => e.id === "default") ?? profiles[0];
  const fresh: Draft = { profileId: start.id, profile: copy(start.profile), outputBase: "" };
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? "null");
    if (saved?.profile) {
      withoutFlavor(saved.profile.criteria);
      // Kept before profiles had a second look: off.
      saved.profile.check = { on: false, screen: false, ...saved.profile.check };
      // Kept before a profile said which sense leads and how the picture is watched: as it was.
      saved.profile.lead ??= "said";
      saved.profile.seeing = { ...fresh.profile.seeing, ...saved.profile.seeing };
      return { profileId: saved.profileId, profile: saved.profile, outputBase: saved.outputBase ?? "" };
    }
    const old = JSON.parse(localStorage.getItem(OLD_KEY) ?? "null");
    if (old?.criteria) return fromOldSettings(old, fresh.profile);
  } catch {
    // Unreadable: start over.
  }
  return fresh;
}

/** The speech models folder a draft from before settings profiles chose ("": none): read before the draft is saved
 *  again without it. */
export function oldModelsDir(): string {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) ?? "null") ?? JSON.parse(localStorage.getItem(OLD_KEY) ?? "null");
    return typeof saved?.modelsDir === "string" ? saved.modelsDir : "";
  } catch {
    return "";
  }
}

export function saveDraft(draft: Draft) {
  localStorage.setItem(KEY, JSON.stringify(draft));
}

/** Settings saved before profiles, as an unsaved profile: their criteria, notes about the VOD, model, speech and
 *  folders. Outputs and the Advanced settings start from `base`. */
/** Criteria kept before they lost their overall flavor: it reads as the first good moment, as the engine reads it. */
function withoutFlavor(criteria: { description?: string; include: string[] }) {
  const flavor = criteria.description?.trim().replace(/\.+$/, "");
  delete criteria.description;
  if (flavor) criteria.include = [flavor, ...(criteria.include ?? [])];
}

function fromOldSettings(old: any, base: Profile): Draft {
  const criteria = { ...base.criteria, ...old.criteria };
  delete criteria.id;
  delete criteria.name;
  withoutFlavor(criteria);
  criteria.categories = (criteria.categories as CategoryDef[]).map((c) => ({ ...c, highlight: c.highlight ?? true }));
  criteria.context = old.context ?? "";
  criteria.custom_prompt = old.useCustomPrompt && old.customPrompt?.trim() ? old.customPrompt : null;
  const profile: Profile = {
    ...base,
    name: "My settings",
    base_url: old.baseUrl?.trim() || null,
    model: { provider: old.provider ?? base.model.provider, model: old.model ?? "" },
    criteria,
    speech: {
      model: old.speechModel ?? base.speech.model,
      language: old.language || null,
      vocabulary: Array.isArray(old.vocabulary) ? old.vocabulary : [],
      use_gpu: old.useGpu ?? base.speech.use_gpu,
    },
  };
  return { profileId: null, profile, outputBase: old.outputBase ?? "" };
}

/** A request's settings as a draft: what "Open in Setup" shows, unchanged. */
export function draftOf(request: RunRequest): Draft {
  const { vod: _vod, job_name: _name, segment: _segment, transcript: _transcript, output_base, models_dir: _dir, ...profile } =
    copy(request);
  return { profileId: null, profile, outputBase: output_base ?? "" };
}

/** Whether `profile` differs from `saved`; outputs compare as a set. */
export function changed(profile: Profile, saved: Profile): boolean {
  const canonical = (p: Profile) => JSON.stringify({ ...p, outputs: p.outputs.map(outputKey).sort() });
  return canonical(profile) !== canonical(saved);
}

/** What tells outputs apart: a montage and a selects timeline each, lists and transcripts by format. */
const outputKey = (o: OutputRequest) => (o.tier === "text" || o.tier === "transcript" ? `${o.tier}:${o.format}` : o.tier);

/** Outputs as the Outputs section offers them, each in the engine's field order. */
export const outputs = {
  montage: (): OutputRequest => ({
    tier: "montage",
    target_s: 300,
    format: "fcp7_xml",
    bumper: { source: { kind: "none" }, length_s: 0, at_ends: false },
  }),
  selects: (): OutputRequest => ({ tier: "selects", format: "fcp7_xml", gap_s: 1 }),
  text: (format: "markdown" | "csv" | "json"): OutputRequest => ({ tier: "text", format }),
  transcript: (format: "srt" | "vtt" | "txt" | "json"): OutputRequest => ({ tier: "transcript", format }),
};

export function hasOutput(profile: Profile, output: OutputRequest): boolean {
  return profile.outputs.some((o) => outputKey(o) === outputKey(output));
}

/** Adds `output` (with its defaults) or removes the profile's own of its kind. */
export function setOutput(profile: Profile, output: OutputRequest, on: boolean) {
  const rest = profile.outputs.filter((o) => outputKey(o) !== outputKey(output));
  profile.outputs = on ? [...rest, output] : rest;
}

/** `5:00`: a montage length as the Outputs section shows it. */
export const minutes = (s: number) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`;

/** A category id from its name: letters and digits (any language), lowercase, other characters as `_` (the
 *  engine tidies ids the same way before a run). */
export function slug(label: string): string {
  return label
    .normalize("NFKC")
    .toLowerCase()
    .trim()
    .replace(/[^\p{L}\p{N}_-]+/gu, "_")
    .replace(/^[_-]+|[_-]+$/g, "");
}

/** A new, empty category (for review until it's checked as a highlight). */
export function newCategory(): CategoryDef {
  return { id: "", label: "", description: "", highlight: false };
}

/** Capitalized words from the notes about the VOD: likely names the recognizer should expect. */
export function namesFrom(text: string): string[] {
  const common = new Set(["The", "A", "An", "And", "Or", "But", "We", "I", "He", "She", "They", "It", "On", "In", "Of"]);
  const found = text.match(/\b[A-Z][\p{L}\d'’-]+/gu) ?? [];
  return [...new Set(found.filter((w) => !common.has(w)))];
}

export interface Recent {
  vod: string;
  outputDir: string;
  /** The job file (older entries: only the output folder). */
  path?: string;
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
