<script lang="ts">
  // What this installation runs, kept as settings profiles: the language models set up (where each runs, the API key
  // when it needs one, a test), where speech models are kept, GPU use. Each change is saved at once; Setup picks
  // models from here.
  import { ask } from "@tauri-apps/plugin-dialog";
  import { onMount } from "svelte";
  import OllamaModels from "../components/OllamaModels.svelte";
  import Section from "../components/Section.svelte";
  import {
    api,
    type AppInfo,
    type ModelInfo,
    type ModelRef,
    type ModelSetup,
    type Settings,
    type SpeechModel,
  } from "../lib/api";
  import type { Provider } from "../lib/draft";
  import { errorText, size } from "../lib/format";
  import { pollMemory } from "../lib/memory.svelte";
  import { pickFolder } from "../lib/pick";
  import { speechNotes } from "../lib/speech";
  import { addressOf, envNames, needsKey, providerOf, providers, runtimeName } from "../lib/providers";
  import {
    active,
    createSettings,
    deleteSettings,
    downloadSpeech,
    loadSettings,
    readKeys,
    sameModel,
    saveSettings,
    speechDownload,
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

  // Adding a model: where it runs (provider, address, API key), a connection check that lists what it has, then one.
  type Check =
    | { state: "idle" }
    | { state: "checking" }
    | { state: "ok"; at: Date }
    | { state: "failed"; at: Date; error: string };
  let provider = $state<Provider>("ollama");
  let address = $state("");
  let found = $state<ModelInfo[]>([]);
  let chosen = $state("");
  let check = $state<Check>({ state: "idle" });
  const base = $derived(address.trim() || null);
  const runtime = $derived(runtimeName(provider));
  const where = $derived(addressOf(provider, base));
  const isSetUp = (model: ModelRef) => !!settings?.models.some((m) => sameModel(m.model, model));
  /** Waits until `ms` after `since`: a check that answers at once still shows that it ran. */
  const atLeast = (since: number, ms: number) =>
    new Promise((done) => setTimeout(done, Math.max(0, since + ms - Date.now())));

  async function checkModels() {
    check = { state: "checking" };
    const started = Date.now();
    try {
      const list = await api.listModels(provider, base);
      await atLeast(started, 600);
      found = list;
      // The first one not set up yet.
      chosen = (list.find((m) => !isSetUp({ provider, model: m.id })) ?? list[0])?.id ?? "";
      check = { state: "ok", at: new Date() };
    } catch (e) {
      await atLeast(started, 600);
      found = [];
      check = { state: "failed", at: new Date(), error: errorText(e) };
    }
  }

  // Checked on arrival and when where it runs changes (after a pause in typing); an API without a key has nothing to
  // check yet.
  $effect(() => {
    void base;
    if (needsKey(provider) && !keySource) return;
    const timer = setTimeout(checkModels, 400);
    return () => clearTimeout(timer);
  });

  const add = () =>
    change((s) => {
      const model: ModelRef = { provider, model: chosen.trim() };
      const size_bytes = found.find((m) => m.id === model.model)?.size_bytes ?? null;
      s.models = [...s.models.filter((m) => !sameModel(m.model, model)), { model, base_url: base, size_bytes }];
    });

  const removeModel = (model: ModelRef) => change((s) => (s.models = s.models.filter((m) => !sameModel(m.model, model))));

  // Test: one small question that needs a structured answer, as a run asks; it loads the model.
  type Test =
    | { state: "testing" }
    | { state: "ok"; seconds: number; at: Date }
    | { state: "failed"; error: string; at: Date };
  let tests = $state<Record<string, Test>>({});
  const testKey = (m: ModelSetup) => `${m.model.provider}|${m.base_url ?? ""}|${m.model.model}`;

  async function testModel(m: ModelSetup) {
    const key = testKey(m);
    tests[key] = { state: "testing" };
    try {
      const r = await api.testModel(m.model.provider, m.base_url ?? null, m.model.model);
      tests[key] = { state: "ok", seconds: r.seconds, at: new Date() };
    } catch (e) {
      tests[key] = { state: "failed", error: errorText(e), at: new Date() };
    }
    pollMemory();
  }

  // API keys: typed here once, then kept only in the OS keychain.
  const keySource = $derived(active.keys[provider]);
  let keyText = $state("");
  let keyError = $state("");

  async function refreshKeys() {
    try {
      await readKeys();
    } catch (e) {
      keyError = errorText(e);
    }
  }
  onMount(refreshKeys);

  async function saveKey() {
    keyError = "";
    try {
      await api.setApiKey(provider, keyText);
      keyText = "";
      await refreshKeys();
    } catch (e) {
      keyError = errorText(e);
    }
  }

  async function deleteKey() {
    keyError = "";
    try {
      await api.deleteApiKey(provider);
      await refreshKeys();
    } catch (e) {
      keyError = errorText(e);
    }
  }

  // Speech: where models are kept, which Setup offers (those checked; none chosen yet, the ones downloaded), and
  // downloading one.
  let speech = $state<SpeechModel[]>([]);
  let asked = 0;
  async function readSpeech() {
    const n = ++asked;
    const list = await api.speechModels();
    if (n === asked) speech = list;
  }
  // Again after each change is saved, and when a download ends.
  $effect(() => {
    void active.settings;
    void speechDownload.id;
    readSpeech();
  });
  const offeredCount = $derived(speech.filter((s) => s.set_up).length);

  const setUpSpeech = (id: string, on: boolean) =>
    change((s) => {
      const now = speech.filter((m) => m.set_up).map((m) => m.id);
      const next = on ? [...now, id] : now.filter((m) => m !== id);
      s.speech.models = speech.map((m) => m.id).filter((m) => next.includes(m));
    });


  /** The speech models folder in the file manager (it's made on the first download). */
  async function openModelsDir() {
    const at = await api.pickerStart(settings?.speech.models_dir || app.models_dir);
    if (at) await attempt(() => api.openPath(at));
  }

  async function deleteSpeech(s: SpeechModel) {
    const sure = await ask(`Delete ${s.id} (${size(s.size)})? It downloads again when it's used.`, {
      title: "Delete speech model",
      kind: "warning",
    });
    if (!sure) return;
    await attempt(async () => {
      await api.deleteSpeechModel(s.id);
      await loadSettings();
    });
  }

  async function pickModelsDir() {
    const d = await pickFolder("Folder for speech models", settings?.speech.models_dir || app.models_dir);
    if (d) await change((s) => (s.speech.models_dir = d));
  }
</script>

<div class="settings">
  <div class="row between">
    <h1>Settings</h1>
    <button class="primary" onclick={onback}>Done</button>
  </div>
  <p class="muted">
    What this PC runs: language models and where each runs, speech models, GPU. Saved as you change them; Setup picks
    models from here.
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

    <Section title="Language models" hint="Setup offers these. API keys stay in the OS keychain.">
      {#if settings.models.length}
        <div class="models">
          {#each settings.models as m (testKey(m))}
            {@const t = tests[testKey(m)]}
            <div class="model">
              <div class="grow">
                <div><b>{m.model.model}</b></div>
                <div class="faint small">
                  {runtimeName(m.model.provider)} · <span class="mono">{addressOf(m.model.provider, m.base_url)}</span>
                  {#if m.size_bytes}· {size(m.size_bytes)}{/if}
                </div>
                {#if needsKey(m.model.provider) && active.keys[m.model.provider] === null}
                  <div class="small danger-text">No API key saved for {runtimeName(m.model.provider)}: add one below.</div>
                {/if}
                {#if t?.state === "testing"}
                  <div class="small"><span class="spin">◐</span> Asking a test question (it loads into memory first: can take a minute)…</div>
                {:else if t?.state === "ok"}
                  <div class="small ok-text">✓ Answered in {t.seconds.toFixed(1)} s · {time(t.at)} · ready for a run</div>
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
              <button class="ghost small" onclick={() => removeModel(m.model)}>Remove</button>
            </div>
          {/each}
        </div>
      {:else}
        <p class="faint">None set up yet: add one below.</p>
      {/if}

      <h3>Add a model</h3>
      <div class="grid2">
        <label class="field">
          <span>Runs on</span>
          <select bind:value={provider}>
            {#each providers as p}<option value={p.id}>{p.label}</option>{/each}
          </select>
        </label>
        <label class="field">
          <span>Address</span>
          <input type="text" bind:value={address} placeholder={providerOf(provider).url} />
        </label>
      </div>
      {#if needsKey(provider)}
        <div class="field">
          <span>API key <span class="faint">· kept in OS keychain, never in profiles, job files or logs</span></span>
          <div class="row">
            <input
              type="password"
              bind:value={keyText}
              autocomplete="off"
              placeholder={keySource === "keychain"
                ? "saved (paste a new one to replace it)"
                : keySource === "environment"
                  ? `from ${envNames[provider]} (paste one to save it here)`
                  : "paste key"}
            />
            <button onclick={saveKey} disabled={!keyText.trim()}>Save key</button>
            {#if keySource === "keychain"}<button class="ghost" onclick={deleteKey}>Delete key</button>{/if}
          </div>
          {#if keyError}<span class="small danger-text">{keyError}</span>{/if}
        </div>
      {/if}
      <div class="status {needsKey(provider) && keySource === null ? 'failed' : check.state}">
        {#if needsKey(provider) && keySource === null}
          <span class="mark">✗</span> No API key saved for {runtime}: paste one above.
        {:else if check.state === "checking"}
          <span class="spin">◐</span> Connecting to {runtime} at <span class="mono">{where}</span>…
        {:else if check.state === "ok"}
          <span class="mark">✓</span>
          Connected to {runtime} at <span class="mono">{where}</span> · {found.length} model{found.length === 1 ? "" : "s"}
          · checked {time(check.at)}
        {:else if check.state === "failed"}
          <span class="mark">✗</span> Can't reach {runtime} at <span class="mono">{where}</span> · checked {time(check.at)}
          <div class="faint">{check.error}</div>
          {#if provider === "ollama"}
            <div class="muted">Is Ollama running? Get it from ollama.com; models download here once it is.</div>
          {/if}
        {:else}
          Not checked yet.
        {/if}
        {#if check.state === "ok" && !found.length}
          <div class="warn-text">
            {provider === "ollama" ? "No models there yet: get one below." : "No models there yet: type its name below."}
          </div>
        {/if}
      </div>
      {#if provider === "ollama"}
        <div class="row">
          <button onclick={checkModels} disabled={check.state === "checking"}>
            {check.state === "checking" ? "Checking…" : "Check connection"}
          </button>
        </div>
        <!-- Kept while a check runs (each download and delete checks again), so it keeps what's typed and under way. -->
        {#if check.state === "ok" || check.state === "checking"}<OllamaModels {found} {base} refresh={checkModels} />{/if}
      {:else}
      <div class="row">
        <label class="field grow">
          <span>Model</span>
          {#if found.length}
            <select bind:value={chosen}>
              {#each found as m}
                <option value={m.id}>
                  {m.id}{m.size_bytes ? ` · ${size(m.size_bytes)}` : ""}{isSetUp({ provider, model: m.id }) ? " · set up" : ""}
                </option>
              {/each}
            </select>
          {:else}
            <input type="text" bind:value={chosen} placeholder="model name, e.g. qwen3.5:9b" />
          {/if}
        </label>
        <div class="field">
          <span>&nbsp;</span>
          <div class="row">
            <button onclick={checkModels} disabled={check.state === "checking"}>
              {check.state === "checking" ? "Checking…" : "Check connection"}
            </button>
            <button class="primary" onclick={add} disabled={!chosen.trim()}>Add</button>
          </div>
        </div>
      </div>
      {#if provider === "lmstudio" || provider === "llamacpp"}
        <p class="faint small">{runtime} downloads and deletes its own models.</p>
      {/if}
      {/if}
    </Section>

    <Section
      title="Speech recognition"
      hint="Setup offers the speech models checked here. Each downloads once (on first use, or here), checked against its published SHA-256."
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
      <div class="speech">
        {#each speech as s (s.id)}
          <label class="check" title={s.set_up && offeredCount === 1 ? "Setup needs one" : "Offered in Setup"}>
            <input
              type="checkbox"
              checked={s.set_up}
              disabled={s.set_up && offeredCount === 1}
              onchange={(e) => setUpSpeech(s.id, e.currentTarget.checked)}
            />
            <span class="mono">{s.id}</span>
          </label>
          <span class="faint small">{size(s.size)} · {speechNotes[s.id] ?? ""}</span>
          <span class="small state">
            {#if s.installed}
              <span class="ok-text">downloaded</span>
              <button class="ghost small" onclick={() => deleteSpeech(s)}>Delete</button>
            {:else if speechDownload.id === s.id}
              <span class="bar loading"><span style:width="{speechDownload.f * 100}%"></span></span>
              {Math.round(speechDownload.f * 100)}%
              <button class="ghost small" onclick={() => api.cancelDownload()}>Cancel</button>
            {:else}
              <span class="faint">not downloaded</span>
              <button class="small" onclick={() => downloadSpeech(s.id)} disabled={!!speechDownload.id}>Download</button>
            {/if}
          </span>
        {/each}
      </div>
      {#if speechDownload.error}<div class="small danger-text">{speechDownload.error}</div>{/if}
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
  .speech {
    display: grid;
    grid-template-columns: max-content 1fr max-content;
    gap: 6px 14px;
    align-items: center;
  }
  .state {
    display: flex;
    gap: 8px;
    align-items: center;
    justify-content: flex-end;
  }
  .loading {
    display: inline-block;
    width: 120px;
  }
  .loading > span {
    display: block;
    height: 100%;
    background: linear-gradient(90deg, var(--accent), var(--accent-2));
  }
  .status {
    font-size: 13px;
    padding: 9px 12px;
    border-radius: 10px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .status.ok {
    border-color: #2b5a43;
  }
  .status.ok .mark {
    color: var(--ok);
    font-weight: 700;
  }
  .status.failed {
    border-color: #6a2d38;
  }
  .status.failed .mark {
    color: var(--danger);
    font-weight: 700;
  }
  .status.checking {
    border-color: var(--accent);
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
