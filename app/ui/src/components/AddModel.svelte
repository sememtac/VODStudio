<script lang="ts">
  // Adding a model of one kind (language or vision), as Settings does for each: where it runs (provider, address, API
  // key), a connection check that lists what it has of the kind, then one: from Ollama's catalog (the model browser,
  // held to the kind), or by name from a runtime that manages its own models, or from an API.
  import { onMount } from "svelte";
  import ModelBrowser from "./ModelBrowser.svelte";
  import { api, type ApiKey, type Held, type Kind, type Place } from "../lib/api";
  import { errorText, size } from "../lib/format";
  import { layers } from "../lib/layers";
  import { addressOf, known, needsKey, providerOf, runtimeName } from "../lib/providers.svelte";
  import { active, loadSettings, readKeys } from "../lib/settings.svelte";

  let { kind }: { kind: Kind } = $props();

  const time = (d: Date) => d.toLocaleTimeString();
  let error = $state("");

  // Where it runs (provider, address, API key), a connection check that lists what it has, then one.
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
  /** Where the models checked and browsed here are kept. */
  const place = $derived<Place>({ at: "runtime", provider, base_url: base });
  const where = $derived(addressOf(provider, base));
  /** What the models are called here: "model", "vision model". */
  const noun = $derived(kind === "vision" ? "vision model" : "model");
  /** Waits until `ms` after `since`: a check that answers at once still shows that it ran. */
  const atLeast = (since: number, ms: number) =>
    new Promise((done) => setTimeout(done, Math.max(0, since + ms - Date.now())));

  async function checkModels() {
    check = { state: "checking" };
    const started = Date.now();
    try {
      const list = await api.catalogHeld(place, kind);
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

  /** Sets the model chosen up as a model of this kind (a language model with vision support as a vision model too),
   *  then reads both again. */
  async function add() {
    error = "";
    const id = chosen.trim();
    try {
      await api.catalogOffer(place, kind, id, true, found.find((m) => m.id === id)?.size ?? null);
      await loadSettings();
      await checkModels();
    } catch (e) {
      error = errorText(e);
    }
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
</script>

<h3>Add a {noun}</h3>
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
    (https://open.bigmodel.cn/api/paas/v4), OpenRouter, Mistral, or a vLLM server. A server that can't hold a reply to a
    schema is asked for JSON with the schema in the prompt.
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
    Connected to {runtime} at <span class="mono">{where}</span> · {found.length} {noun}{found.length === 1 ? "" : "s"}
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
      {info?.installs ? `No ${noun}s there yet: get one below.` : `No ${noun}s there yet: type its name below.`}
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
    <ModelBrowser {place} {kind} onchange={checkModels} />
  {/if}
{:else}
  <div class="row">
    <label class="field grow">
      <span>{kind === "vision" ? "Vision model" : "Model"}</span>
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
  {#if kind === "vision" && found.length && found.every((m) => m.can === null)}
    <p class="faint small">{runtime} can't say which of its models have vision support: a run asks the model first.</p>
  {/if}
  {#if info?.local && !info.installs}
    <p class="faint small">{runtime} downloads and deletes its own models.</p>
  {/if}
{/if}
{#if error}<div class="small danger-text">{error}</div>{/if}

<style>
  .grow {
    flex: 1;
  }
  .small {
    font-size: 12.5px;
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
