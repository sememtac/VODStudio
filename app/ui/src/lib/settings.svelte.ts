// The settings profile in use: what this installation runs (the language models set up, where speech models are
// kept, GPU use). Setup picks models from it; the Settings screen edits it, saving each change.
import {
  api,
  type Kind,
  type KeySource,
  type ModelRef,
  type ModelSetup,
  type Place,
  type Profile,
  type ProfileList,
  type Settings,
} from "./api";
import { errorText } from "./format";
import { known } from "./providers.svelte";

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

/** A model installing (none: `id` null): its step, how much of the part downloading now is done, and why the last
 *  one failed. */
interface Install {
  id: string | null;
  status: string;
  completed: number | null;
  total: number | null;
  error: string;
}

const idle = (): Install => ({ id: null, status: "", completed: null, total: null, error: "" });

/** The model installing of each kind, one at a time per kind; leaving Settings doesn't lose it. */
export const installs = $state<Record<Kind, Install>>({ language: idle(), speech: idle() });

/** The kind of model kept at `place`: a runtime's are language models, the speech models folder's speech models. */
export const kindOf = (place: Place): Kind => (place.at === "runtime" ? "language" : "speech");

/** Installs model `id` at `place` (into a runtime; a speech model into the speech models folder); whether it got
 *  there. */
export async function install(place: Place, id: string) {
  const now = installs[kindOf(place)];
  Object.assign(now, { id, status: "starting", completed: null, total: null, error: "" });
  try {
    await api.catalogInstall(place, id, (p) =>
      Object.assign(now, { status: p.status, completed: p.completed, total: p.total }),
    );
    return true;
  } catch (e) {
    const why = errorText(e);
    if (why !== "cancelled") now.error = `${id}: ${why}`;
    return false;
  } finally {
    now.id = null;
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
  for (const p of known.list.filter((p) => p.key)) active.keys[p.id] = (await api.apiKey(p.id, null)).source;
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
