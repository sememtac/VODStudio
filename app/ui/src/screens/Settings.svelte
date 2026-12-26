<script lang="ts">
  // What this installation runs, kept as settings profiles: the language models set up (where each runs, the API key
  // when it needs one, a test, vision support: a vision model is one of them), where speech models are kept, GPU use.
  // Each change is saved at once; Setup picks models from here.
  import { ask } from "@tauri-apps/plugin-dialog";
  import { onMount, untrack } from "svelte";
  import ModelBrowser from "../components/ModelBrowser.svelte";
  import Section from "../components/Section.svelte";
  import {
    api,
    type ApiKey,
    type AppInfo,
    type Held,
    type ModelRef,
    type ModelSetup,
    type Place,
    type Settings,
  } from "../lib/api";
  import { errorText, size } from "../lib/format";
  import { layers } from "../lib/layers";
  import { pollMemory } from "../lib/memory.svelte";
  import { pickFolder } from "../lib/pick";
  import { addressOf, known, needsKey, providerOf, runtimeName } from "../lib/providers.svelte";
  import {
    active,
    createSettings,
    deleteSettings,
    loadSettings,
    readKeys,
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

  // Adding a model: where it runs (provider, address, API key), a connection check that lists what it has, then one.
  type Check =
    | { state: "idle" }
    | { state: "checking" }
    | { state: "ok"; at: Date }
    | { state: "failed"; at: Date; error: string };
  let provider = $state(known.list[0]?.id ?? "");
  const info = $derived(providerOf(provider));
  /** Another server: it goes by an address, and may take a key. */
  const other = $derived(!!info && !info.base_url);
  let address = $state("");
  let found = $state<Held[]>([]);
  let chosen = $state("");
  let check = $state<Check>({ state: "idle" });
  const base = $derived(address.trim() || null);
  const runtime = $derived(runtimeName(provider, base));
  /** Where the language models checked and browsed here are kept. */
  const place = $derived<Place>({ at: "runtime", provider, base_url: base });
  const where = $derived(addressOf(provider, base));
  /** Waits until `ms` after `since`: a check that answers at once still shows that it ran. */
  const atLeast = (since: number, ms: number) =>
    new Promise((done) => setTimeout(done, Math.max(0, since + ms - Date.now())));

  async function checkModels() {
    check = { state: "checking" };
    const started = Date.now();
    try {
      const list = await api.catalogHeld(place);
      await atLeast(started, 600);
      found = list;
      // The first one not set up yet.
      chosen = (list.find((m) => !m.offered) ?? list[0])?.id ?? "";
      check = { state: "ok", at: new Date() };
    } catch (e) {
      await atLeast(started, 600);
      found = [];
      check = { state: "failed", at: new Date(), error: errorText(e) };
    }
  }

  // Checked on arrival and when where it runs changes (after a pause in typing), another server's key looked up with
  // it; an API without a key, or another server without an address, has nothing to check yet.
  $effect(() => {
    void base;
    const waiting = (needsKey(provider) && !keySource) || (other && !base);
    const timer = setTimeout(
      () => {
        readServerKey();
        if (waiting) {
          found = [];
          check = { state: "idle" };
        } else {
          checkModels();
        }
      },
      waiting ? 0 : 400,
    );
    return () => clearTimeout(timer);
  });

  /** Offers a model in Setup, or stops offering it (the engine's `Settings::offer`), then reads both again. */
  async function offer(model: ModelRef, on: boolean, at: string | null, bytes: number | null) {
    error = "";
    try {
      await api.catalogOffer({ at: "runtime", provider: model.provider, base_url: at }, model.model, on, bytes);
      await loadSettings();
      if (model.provider === provider) await checkModels();
    } catch (e) {
      error = errorText(e);
    }
  }
  const add = () => offer({ provider, model: chosen.trim() }, true, base, found.find((m) => m.id === chosen.trim())?.size ?? null);
  const removeModel = (m: ModelSetup) => offer(m.model, false, m.base_url ?? null, null);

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

  // API keys: typed here once, then kept only in the OS keychain: a known API's, or another server's, each its own
  // (one on this machine takes none).
  let serverKey = $state<ApiKey | null>(null);
  const keySource = $derived(needsKey(provider) ? active.keys[provider] : (serverKey?.source ?? null));
  /** The key field shows: a known API's, or another server's (kept for its address, so it waits for one). */
  const asksKey = $derived(needsKey(provider) || other);
  /** Another server that takes no key yet: no address, or one on this machine. */
  const keyless = $derived(other && !serverKey?.entry);
  let keyText = $state("");
  let keyError = $state("");

  async function readServerKey() {
    keyError = "";
    if (!other || !base) {
      serverKey = null;
      return;
    }
    try {
      serverKey = await api.apiKey(provider, base);
    } catch (e) {
      serverKey = null;
      keyError = errorText(e);
    }
  }

  async function refreshKeys() {
    try {
      await readKeys();
      await readServerKey();
    } catch (e) {
      keyError = errorText(e);
    }
  }
  onMount(refreshKeys);

  async function saveKey() {
    keyError = "";
    try {
      await api.setApiKey(provider, base, keyText);
      keyText = "";
      await refreshKeys();
      checkModels();
    } catch (e) {
      keyError = errorText(e);
    }
  }

  async function deleteKey() {
    keyError = "";
    try {
      await api.deleteApiKey(provider, base);
      await refreshKeys();
      checkModels();
    } catch (e) {
      keyError = errorText(e);
    }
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
      title="Language and vision models"
      hint="Setup offers these: as language model, and as vision model where they have vision support. API keys stay in the OS keychain."
    >
      {#if settings.models.length}
        <div class="models">
          {#each settings.models as m (testKey(m))}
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
              <button class="ghost small" onclick={() => removeModel(m)}>Remove</button>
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
            {#each known.list as p}<option value={p.id}>{p.name}</option>{/each}
          </select>
        </label>
        <label class="field">
          <span>Address</span>
          <input
            type="text"
            bind:value={address}
            placeholder={info?.base_url ? `${info.base_url} (default)` : "https://api.example.com/v1 (required)"}
          />
        </label>
      </div>
      {#if other}
        <p class="faint small">
          Any API that follows OpenAI's chat format, at its address: DeepSeek (https://api.deepseek.com), Zhipu GLM
          (https://open.bigmodel.cn/api/paas/v4), OpenRouter, Mistral, or a vLLM server. A server that can't hold a reply
          to a schema is asked for JSON with the schema in the prompt.
        </p>
      {/if}
      {#if asksKey}
        <div class="field">
          <span>
            API key{needsKey(provider) ? "" : ", if it asks for one"}
            <span class="faint">· kept in OS keychain{needsKey(provider) ? "" : " for this server"}, never in profiles, job files or logs</span>
          </span>
          <div class="row">
            <input
              type="password"
              bind:value={keyText}
              autocomplete="off"
              disabled={keyless}
              placeholder={other && !base
                ? "its address first: each server keeps its own key"
                : keyless
                  ? serverKey
                    ? "a server on this machine takes no key"
                    : "an address it can read first"
                  : keySource === "keychain"
                    ? "saved (paste a new one to replace it)"
                    : keySource === "environment"
                      ? `from ${info?.env_var} (paste one to save it here)`
                      : needsKey(provider)
                        ? "paste key"
                        : "paste key (if the server needs one)"}
            />
            <button onclick={saveKey} disabled={keyless || !keyText.trim()}>Save key</button>
            {#if keySource === "keychain"}<button class="ghost" onclick={deleteKey}>Delete key</button>{/if}
          </div>
          {#if keyError}<span class="small danger-text">{keyError}</span>{/if}
        </div>
      {/if}
      <div class="status {needsKey(provider) && keySource === null ? 'failed' : check.state}">
        {#if other && !base}
          Enter the server's address above.
        {:else if needsKey(provider) && keySource === null}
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
          {#if info?.installs}
            <div class="muted">Is {runtime} running? Models download here once it is.</div>
          {/if}
        {:else}
          Not checked yet.
        {/if}
        {#if check.state === "ok" && !found.length}
          <div class="warn-text">
            {info?.installs ? "No models there yet: get one below." : "No models there yet: type its name below."}
          </div>
        {/if}
      </div>
      {#if info?.installs}
        <div class="row">
          <button onclick={checkModels} disabled={check.state === "checking"}>
            {check.state === "checking" ? "Checking…" : "Check connection"}
          </button>
        </div>
        <!-- Kept while a check runs (each download and delete checks again), so it keeps what's typed and under way. -->
        {#if check.state === "ok" || check.state === "checking"}
          <ModelBrowser {place} onchange={checkModels} />
        {/if}
      {:else}
      <div class="row">
        <label class="field grow">
          <span>Model</span>
          {#if found.length}
            <select bind:value={chosen}>
              {#each found as m}
                <option value={m.id}>
                  {[m.id, m.size ? size(m.size) : "", ...layers(m.can).map((l) => l.label), m.offered ? "set up" : ""]
                    .filter(Boolean)
                    .join(" · ")}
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
      {#if info?.local && !info.installs}
        <p class="faint small">{runtime} downloads and deletes its own models.</p>
      {/if}
      {/if}
    </Section>

    <Section
      title="Speech recognition"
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
      <ModelBrowser place={{ at: "speech_folder" }} />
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
