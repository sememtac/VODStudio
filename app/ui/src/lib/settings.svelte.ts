// The settings profile in use: what this installation runs (the language models set up, where speech models are
// kept, GPU use). Setup picks models from it; the Settings screen edits it, saving each change.
import {
  api,
  type KeySource,
  type ModelRef,
  type ModelSetup,
  type Profile,
  type ProfileList,
  type Settings,
} from "./api";
import { errorText } from "./format";
import { keyed } from "./providers";

export const active = $state<{
  id: string;
  settings: Settings | null;
  list: ProfileList<Settings>;
  /** Where each API's key comes from; null: none saved (they're in the OS keychain, not in settings). */
  keys: Partial<Record<string, KeySource | null>>;
}>({
  id: "default",
  settings: null,
  list: { profiles: [], problems: [] },
  keys: {},
});

/** The speech model downloading (none: `id` null), how far it is (0-1), and why the last one failed. */
export const speechDownload = $state<{ id: string | null; f: number; error: string }>({ id: null, f: 0, error: "" });

/** Downloads speech model `id` to the speech models folder of the settings in use. */
export async function downloadSpeech(id: string) {
  speechDownload.id = id;
  speechDownload.f = 0;
  speechDownload.error = "";
  try {
    await api.downloadSpeechModel(id, (f) => (speechDownload.f = f));
  } catch (e) {
    const why = errorText(e);
    if (why !== "cancelled") speechDownload.error = `${id}: ${why}`;
  } finally {
    speechDownload.id = null;
  }
}

/** The model downloading into Ollama (none: `id` null): its step, how much of the part downloading now is done,
 *  and why the last one failed. */
export const modelPull = $state<{
  id: string | null;
  status: string;
  completed: number | null;
  total: number | null;
  error: string;
}>({ id: null, status: "", completed: null, total: null, error: "" });

/** Downloads model `id` into Ollama at `base` (null: the default address); whether it got there. */
export async function pullModel(base: string | null, id: string) {
  Object.assign(modelPull, { id, status: "starting", completed: null, total: null, error: "" });
  try {
    await api.pullModel("ollama", base, id, (p) =>
      Object.assign(modelPull, { status: p.status, completed: p.completed, total: p.total }),
    );
    return true;
  } catch (e) {
    const why = errorText(e);
    if (why !== "cancelled") modelPull.error = `${id}: ${why}`;
    return false;
  } finally {
    modelPull.id = null;
  }
}

/** Reads the settings profiles and which one is in use, again. */
export async function loadSettings() {
  const s = await api.settingsProfiles();
  active.list = s.list;
  active.id = s.in_use;
  active.settings = s.list.profiles.find((e) => e.id === s.in_use)?.profile ?? null;
}

/** Reads where each API's key comes from, again. */
export async function readKeys() {
  for (const p of keyed) active.keys[p] = await api.apiKeySource(p);
}

/** Saves the settings in use as they are now. */
export async function saveSettings() {
  if (!active.settings) return;
  await api.saveSettings(active.id, $state.snapshot(active.settings));
  await loadSettings();
}

/** Makes `id` the settings profile in use. */
export async function useSettings(id: string) {
  await api.useSettings(id);
  await loadSettings();
}

/** Saves `settings` as a new settings profile and uses it. */
export async function createSettings(settings: Settings) {
  await useSettings(await api.saveSettings(null, settings));
}

/** Deletes settings profile `id` (a shipped one: the user's changes to it); after one of the user's own, the default
 *  is in use. */
export async function deleteSettings(id: string, shipped: boolean) {
  await api.deleteSettings(id);
  if (!shipped) await api.useSettings("default");
  await loadSettings();
}

/** What a draft from before settings profiles chose, once, as the default settings: its model and where it runs,
 *  GPU use and the speech models folder (`modelsDir`). */
export async function migrateSettings(profile: Profile, modelsDir: string) {
  if (!active.settings || active.list.profiles.some((e) => e.saved)) return;
  const models = profile.model.model ? [{ model: { ...profile.model }, base_url: profile.base_url ?? null }] : [];
  if (!models.length && !modelsDir && profile.speech.use_gpu) return;
  active.settings.models = models;
  active.settings.speech = { models_dir: modelsDir || null, use_gpu: profile.speech.use_gpu };
  await saveSettings();
}

export const sameModel = (a: ModelRef, b: ModelRef) => a.provider === b.provider && a.model === b.model;

/** `model` as set up in the settings in use. */
export const setupOf = (model: ModelRef): ModelSetup | null =>
  active.settings?.models.find((m) => sameModel(m.model, model)) ?? null;
