<script lang="ts">
  // What this installation runs, kept as settings profiles: the models set up for each layer (language, vision,
  // speech), each with where it runs, the API key when it needs one, a test; where speech models are kept, GPU use.
  // Each change is saved at once; Setup picks models from here.
  import { ask } from "@tauri-apps/plugin-dialog";
  import { untrack } from "svelte";
  import AddModel from "../components/AddModel.svelte";
  import ModelBrowser from "../components/ModelBrowser.svelte";
  import Section from "../components/Section.svelte";
  import { api, type AppInfo, type Kind, type ModelSetup, type Settings } from "../lib/api";
  import { errorText, size } from "../lib/format";
  import { layers } from "../lib/layers";
  import { pollMemory } from "../lib/memory.svelte";
  import { pickFolder } from "../lib/pick";
  import { addressOf, needsKey, runtimeName } from "../lib/providers.svelte";
  import {
    active,
    createSettings,
    deleteSettings,
    loadSettings,
    saveSettings,
    useSettings,
  } from "../lib/settings.svelte";

  let { app, onback }: { app: AppInfo; onback: () => void } = $props();

  let error = $state("");
  const settings = $derived(active.settings);
  const entry = $derived(active.list.profiles.find((e) => e.id === active.id) ?? null);
  const shipped = $derived(active.list.profiles.filter((e) => e.shipped));
  const own = $derived(active.list.profiles.filter((e) => !e.shipped));
  const time = (d: Date) => d.toLocaleTimeString();

  /** Makes a change to the settings in use and saves it at once. */
  async function change(edit: (s: Settings) => void) {
    if (!active.settings) return;
    edit(active.settings);
    error = "";
    try {
      await saveSettings();
    } catch (e) {
      error = errorText(e);
    }
  }

  // Settings profiles: switch, new (VODStudio's defaults), copy, delete.
  /** Naming settings to create: from VODStudio's defaults ("new"), or from these ("copy"). */
  let naming = $state<"new" | "copy" | null>(null);
  let newName = $state("");

  async function attempt(action: () => Promise<void>) {
    error = "";
    try {
      await action();
    } catch (e) {
      error = errorText(e);
    }
  }

  function startNaming(kind: "new" | "copy") {
    newName = kind === "new" ? "" : `${settings?.name ?? "Settings"} (copy)`;
    naming = kind;
  }

  const create = () =>
    attempt(async () => {
      const base = naming === "copy" && settings ? $state.snapshot(settings) : await api.defaultSettings();
      await createSettings({ ...base, name: newName.trim() });
      naming = null;
    });

  async function remove() {
    const gone = entry;
    if (!gone?.saved) return;
    const what = gone.shipped ? `your changes to ${gone.profile.name}` : `settings ${gone.profile.name}`;
    if (!(await ask(`Delete ${what}?`, { title: "Delete settings", kind: "warning" }))) return;
    await attempt(() => deleteSettings(gone.id, gone.shipped));
  }

  /** The models set up as `kind`, in the order Setup offers them. */
  const setUpAs = (kind: Kind) => settings?.models.filter((m) => m.kinds.includes(kind)) ?? [];

  /** Sets a model set up as one kind up as `kind` too (the engine's `Settings::offer`). */
  async function addAs(m: ModelSetup, kind: Kind) {
    const place = { at: "runtime" as const, provider: m.model.provider, base_url: m.base_url ?? null };
    await attempt(async () => {
      await api.catalogOffer(place, kind, m.model.model, true, m.size_bytes ?? null);
      await loadSettings();
    });
  }

  /** Takes a model out of `kind`'s list (the engine's `Settings::offer`); set up as no kind, it is no longer set up. */
  async function removeModel(m: ModelSetup, kind: Kind) {
    const place = { at: "runtime" as const, provider: m.model.provider, base_url: m.base_url ?? null };
    await attempt(async () => {
      await api.catalogOffer(place, kind, m.model.model, false, null);
      await loadSettings();
    });
  }

  // Test: one small question that needs a structured answer, as a run asks; it loads the model. Then whether the
  // model reads pictures (`blind`: why it can't be shown any).
  type Test =
    | { state: "testing" }
    | { state: "ok"; seconds: number; blind: string | null; at: Date }
    | { state: "failed"; error: string; at: Date };
  let tests = $state<Record<string, Test>>({});
  const testKey = (m: ModelSetup) => `${m.model.provider}|${m.base_url ?? ""}|${m.model.model}`;

  // What each model set up can do, as its runtime says for nothing (null: asked, no answer yet, or a runtime that
  // can't say: a test asks the model itself whether it reads pictures).
  let abilities = $state<Record<string, string[] | null>>({});
  $effect(() => {
    for (const m of settings?.models ?? []) {
      const key = testKey(m);
      if (key in untrack(() => abilities)) continue;
      abilities[key] = null;
      api.aboutModel(m.model.provider, m.base_url ?? null, m.model.model).then(
        (about) => (abilities[key] = about.can),
        () => {},
      );
    }
  });
  /** What a model set up can do: as its runtime says, with vision as a test just showed it where one ran. */
  const canOf = (m: ModelSetup) => {
    const can = (abilities[testKey(m)] ?? []).filter((c) => c !== "vision");
    const t = tests[testKey(m)];
    const sees = t?.state === "ok" ? t.blind === null : !!abilities[testKey(m)]?.includes("vision");
    return sees ? ["vision", ...can] : can;
  };

  async function testModel(m: ModelSetup) {
    const key = testKey(m);
    tests[key] = { state: "testing" };
    try {
      const r = await api.testModel(m.model.provider, m.base_url ?? null, m.model.model);
      tests[key] = { state: "ok", seconds: r.seconds, blind: r.blind, at: new Date() };
    } catch (e) {
      tests[key] = { state: "failed", error: errorText(e), at: new Date() };
    }
    pollMemory();
  }

  /** The speech models folder in the file manager (it's made on the first download). */
  async function openModelsDir() {
    const at = await api.pickerStart(settings?.speech.models_dir || app.models_dir);
    if (at) await attempt(() => api.openPath(at));
  }

  async function pickModelsDir() {
    const d = await pickFolder("Folder for speech models", settings?.speech.models_dir || app.models_dir);
    if (d) await change((s) => (s.speech.models_dir = d));
  }
</script>

{#snippet setUp(kind: Kind, empty: string)}
  {#if setUpAs(kind).length}
    <div class="models">
      {#each setUpAs(kind) as m (testKey(m))}
        {@const t = tests[testKey(m)]}
        <div class="model">
          <div class="grow">
            <div><b>{m.model.model}</b> {#each layers(canOf(m)) as l (l.label)}<span class="chip" class:faint={l.unused} title={l.title}>{l.label}</span>{/each}</div>
            <div class="faint small">
              {runtimeName(m.model.provider, m.base_url)} · <span class="mono">{addressOf(m.model.provider, m.base_url)}</span>
              {#if m.size_bytes}· {size(m.size_bytes)}{/if}
            </div>
            {#if needsKey(m.model.provider) && active.keys[m.model.provider] === null}
              <div class="small danger-text">No API key saved for {runtimeName(m.model.provider)}: add one below.</div>
            {/if}
            {#if t?.state === "testing"}
              <div class="small"><span class="spin">◐</span> Asking a test question (it loads into memory first: can take a minute)…</div>
            {:else if t?.state === "ok"}
              <div class="small ok-text">✓ Answered in {t.seconds.toFixed(1)} s · {time(t.at)} · ready for a run</div>
              <div class="small faint" title={t.blind ?? ""}>
                {t.blind === null ? "Has vision support: can be vision model" : "No vision support"}
              </div>
            {:else if t?.state === "failed"}
              <div class="small danger-text">✗ Didn't answer · {time(t.at)}</div>
              <div class="small faint">{t.error}</div>
            {/if}
          </div>
          <button
            class="small"
            onclick={() => testModel(m)}
            disabled={t?.state === "testing"}
            title="Asks one small question, as a run does (loads the model if it isn't)">Test</button>
          <button class="ghost small" onclick={() => removeModel(m, kind)}>Remove</button>
        </div>
      {/each}
    </div>
  {:else}
    <p class="faint">{empty}</p>
  {/if}
  {#if kind === "vision"}
    <!-- Set up as language model before it said it sees, or added without it: one click away from this list too. -->
    {#each setUpAs("language").filter((m) => !m.kinds.includes("vision") && canOf(m).includes("vision")) as m (testKey(m))}
      <div class="model">
        <div class="grow">
          <div><b>{m.model.model}</b></div>
          <div class="faint small">Set up as language model, and has vision support</div>
        </div>
        <button class="small" onclick={() => addAs(m, "vision")}>Add as vision model</button>
      </div>
    {/each}
  {/if}
{/snippet}

<div class="settings">
  <div class="row between">
    <h1>Settings</h1>
    <button class="primary" onclick={onback}>Done</button>
  </div>
  <p class="muted">
    What this PC runs: language and vision models and where each runs, speech models, GPU. Saved as you change them;
    Setup picks models from here.
  </p>
  {#if error}<div class="notice danger small">{error}</div>{/if}

  {#if settings}
    <section class="card">
      <div class="row wrap">
        <label class="field grow">
          <span>Settings profile <span class="faint">· one per PC or setup</span></span>
          <select value={active.id} onchange={(e) => attempt(() => useSettings(e.currentTarget.value))}>
            <optgroup label="VODStudio's">
              {#each shipped as e}<option value={e.id}>{e.profile.name}{e.saved ? " (changed)" : ""}</option>{/each}
            </optgroup>
            {#if own.length}
              <optgroup label="Yours">
                {#each own as e}<option value={e.id}>{e.profile.name}</option>{/each}
              </optgroup>
            {/if}
          </select>
        </label>
        <div class="field">
          <span>&nbsp;</span>
          <div class="row">
            <button onclick={() => startNaming("new")} title="VODStudio's defaults: no models set up">New…</button>
            <button onclick={() => startNaming("copy")} title="These settings, under a new name">Copy…</button>
            <button class="ghost" onclick={remove} disabled={!entry?.saved}>{entry?.shipped ? "Reset" : "Delete"}</button>
          </div>
        </div>
      </div>
      {#if naming}
        <div class="row">
          <input type="text" bind:value={newName} placeholder="Name, e.g. Laptop" class="grow" />
          <button class="primary" onclick={create} disabled={!newName.trim()}>Create</button>
          <button class="ghost" onclick={() => (naming = null)}>Cancel</button>
        </div>
      {/if}
      {#each active.list.problems as p}<span class="small warn-text">Couldn't read {p}</span>{/each}
    </section>

    <Section
      title="Language models"
      hint="Setup offers these as language model: the one that reads and decides. API keys stay in the OS keychain."
    >
      {@render setUp("language", "None set up yet: add one below.")}
      <AddModel kind="language" />
    </Section>

    <Section
      title="Vision models"
      hint="Setup offers these as vision model: the one that describes frames. One set up as language model with vision support shows here too."
    >
      {@render setUp(
        "vision",
        "None set up yet: add one below. Setup can still use the language model itself where it has vision support.",
      )}
      <AddModel kind="vision" />
    </Section>

    <Section
      title="Speech models"
      hint="Setup offers the speech models checked under On this PC. Each downloads once, checked against its published SHA-256."
    >
      <div class="row wrap">
        <span class="small">Speech models folder: <span class="mono">{settings.speech.models_dir || app.models_dir}</span></span>
        <button class="small" onclick={pickModelsDir}>Change…</button>
        <button class="ghost small" onclick={openModelsDir} title="In the file manager">Open</button>
        {#if settings.speech.models_dir}
          <button class="ghost small" onclick={() => change((s) => (s.speech.models_dir = null))}>Default</button>
        {/if}
      </div>
      {#if app.gpu}
        <label class="check">
          <input
            type="checkbox"
            checked={settings.speech.use_gpu}
            onchange={(e) => {
              const on = e.currentTarget.checked;
              change((s) => (s.speech.use_gpu = on));
            }}
          />
          Transcribe on GPU
        </label>
      {:else}
        <p class="faint small">This build transcribes on the CPU.</p>
      {/if}
      <ModelBrowser place={{ at: "speech_folder" }} kind="speech" />
    </Section>
  {:else}
    <p class="muted">Loading settings…</p>
  {/if}
</div>

<style>
  .settings {
    max-width: 860px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .between {
    justify-content: space-between;
  }
  .wrap {
    flex-wrap: wrap;
  }
  .grow {
    flex: 1;
  }
  .small {
    font-size: 12.5px;
  }
  .models {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .model {
    display: flex;
    gap: 10px;
    align-items: center;
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
  }
  .ok-text {
    color: var(--ok);
  }
  .warn-text {
    color: var(--warn);
  }
  .danger-text {
    color: var(--danger);
  }
  .spin {
    display: inline-block;
    animation: spin 1.2s linear infinite;
    color: var(--accent);
  }
  @keyframes spin {
    to {
      transform: rotate(360deg);
    }
  }
</style>
