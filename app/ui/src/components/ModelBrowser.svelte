<script lang="ts">
  // One model browser for every kind: what's on this PC (each offered in Setup as the kind or not, deletable), the
  // recommended models with whether each fits this PC, and a search whose results open to their variants; each
  // installs with progress. Where they're kept (`place`): a runtime (language and vision models), or the speech models
  // folder's files. A vision browser holds every list to models with vision support.
  import { ask } from "@tauri-apps/plugin-dialog";
  import { onMount } from "svelte";
  import {
    api,
    type Fit,
    type Found,
    type Held,
    type Kind,
    type Place,
    type Source,
    type SourceInfo,
    type Variant,
  } from "../lib/api";
  import { errorText, size } from "../lib/format";
  import { layers } from "../lib/layers";
  import { install, installs, loadSettings } from "../lib/settings.svelte";

  let {
    place,
    kind,
    onchange,
  }: {
    /** Where the models are kept: a runtime that installs models (at its address), or the speech models folder. */
    place: Place;
    /** What they are set up as: language, vision (kept at a runtime too), speech (the speech models folder). */
    kind: Kind;
    /** Something was installed, deleted or offered: for a screen that lists models too. */
    onchange?: () => void;
  } = $props();

  /** What this PC holds and offers; "On this PC" is what's downloaded. */
  let held = $state<Held[]>([]);
  const downloaded = $derived(held.filter((m) => m.downloaded));
  let recommended = $state<Variant[]>([]);
  let found = $state<Found[] | null>(null);
  let query = $state("");
  /** The query the results are for. */
  let asked = $state("");
  /** Where a search looks: one of the kind's sources, or every one (null). */
  let source = $state<Source | null>(null);
  let sources = $state<SourceInfo[]>([]);
  let searching = $state(false);
  /** The found model open, and its variants once read. */
  let opened = $state<{ name: string; variants: Variant[] | null } | null>(null);
  let error = $state("");

  const now = $derived(installs[kind]);
  const have = (id: string) => downloaded.some((m) => m.id.toLowerCase() === id.toLowerCase());
  const offeredCount = $derived(held.filter((m) => m.offered).length);
  const percent = () =>
    now.completed !== null && now.total ? Math.round((now.completed / now.total) * 100) : null;
  const about = (v: Variant) => [v.parameters, v.quantization, size(v.size)].filter(Boolean).join(" · ");
  const speech = $derived(kind === "speech");
  /** A vision search needs no words: it finds what each site lists first. */
  const wordless = $derived(kind !== "language");
  const siteOf = (source: Source) => sources.find((s) => s.source === source)?.site ?? source;
  /** What a search reads, by kind and where it looks. */
  const hints: Record<Kind, Partial<Record<Source | "both", string>>> = {
    language: {
      both: "Searches ollama.com's library, then huggingface.co's GGUF models, known uploaders first; the words go to both. A tag (qwen3.5:27b) downloads as typed.",
      ollama_library: "Searches ollama.com's library; the words go there. A tag (qwen3.5:27b) downloads as typed.",
      hugging_face: "Searches huggingface.co's GGUF models, known uploaders first; the words go there. A tag (hf.co/<repo>:<quant>) downloads as typed.",
    },
    vision: {
      both: "Searches ollama.com's library, then huggingface.co's GGUF models, for models with vision support, known uploaders first; the words go to both (none: what each lists first).",
      ollama_library: "Searches ollama.com's library for models with vision support; the words go there (none: what it lists first).",
      hugging_face: "Searches huggingface.co's GGUF models with vision support, known uploaders first; the words go there (none: the most downloaded).",
    },
    speech: {
      both: "The official whisper.cpp models (on this PC), then fine-tunes on huggingface.co, known uploaders first; the words go there. A fine-tune's words are timed by its top decoder layers.",
      whisper_cpp: "The official whisper.cpp models, on this PC: no search leaves it.",
      hugging_face: "Fine-tunes on huggingface.co, known uploaders first; the words go there. A fine-tune's words are timed by its top decoder layers.",
    },
  };
  const hint = $derived(hints[kind][source ?? "both"] ?? "");
  /** A query naming one thing to install (`qwen3.5:27b`, `hf.co/<repo>:<file>`): offered as typed. */
  const typed = $derived(asked.includes(":") ? asked : "");

  async function attempt(action: () => Promise<unknown>) {
    error = "";
    try {
      await action();
    } catch (e) {
      error = errorText(e);
    }
  }

  async function readHeld() {
    held = await api.catalogHeld(place, kind);
  }

  onMount(() =>
    attempt(async () => {
      [held, recommended, sources] = await Promise.all([
        api.catalogHeld(place, kind),
        api.catalogRecommended(kind),
        api.catalogSources(kind),
      ]);
    }),
  );

  /** Something changed on this PC or in the settings: read both again. */
  async function changed() {
    await loadSettings();
    await readHeld();
    onchange?.();
  }

  async function search() {
    const q = query.trim();
    if (!wordless && !q) return;
    searching = true;
    opened = null;
    asked = q;
    // For a tag, its model: `qwen3.5` for `qwen3.5:27b`, the repository for `hf.co/<repo>:<file>`.
    const words = q.includes(":") ? q.replace(/^hf\.co\//, "").split(":")[0] : q;
    await attempt(async () => (found = await api.catalogSearch(kind, words, source)));
    searching = false;
  }

  /** Looks in `to` (empty: every source) from now on, searching again if there are results to replace. */
  function lookIn(to: string) {
    source = (to || null) as Source | null;
    if (found) search();
  }

  async function toggle(f: Found) {
    if (opened?.name === f.name) {
      opened = null;
      return;
    }
    opened = { name: f.name, variants: null };
    await attempt(async () => {
      const variants = await api.catalogVariants(kind, f.name);
      if (opened?.name === f.name) opened.variants = variants;
    });
  }

  const offer = (m: Held, on: boolean) =>
    attempt(async () => {
      await api.catalogOffer(place, kind, m.id, on, m.size);
      await changed();
    });

  async function remove(m: Held) {
    const bytes = m.size ? ` (${size(m.size)})` : "";
    const question = !speech
      ? `Delete ${m.id} from Ollama? Getting it back means downloading it again.`
      : m.id.startsWith("hf.co/")
        ? `Delete ${m.id}${bytes}? Getting it back means downloading it again.`
        : `Delete ${m.id}${bytes}? It downloads again when it's used.`;
    if (!(await ask(question, { title: "Delete model", kind: "warning" }))) return;
    await attempt(async () => {
      await api.catalogDelete(place, m.id);
      await changed();
    });
  }

  /** Installs `id`, then offers it in Setup, to try. */
  async function get(id: string, bytes: number | null) {
    if (!(await install(place, kind, id))) return;
    await readHeld();
    const m = downloaded.find((i) => i.id.toLowerCase() === id.toLowerCase());
    if (m && !m.offered) await attempt(() => api.catalogOffer(place, kind, m.id, true, bytes ?? m.size));
    await changed();
  }
</script>

{#snippet fitChip(fit: Fit)}
  {#if fit.fit === "gpu"}
    <span class="chip ok">fits GPU</span>
  {:else if fit.fit === "split"}
    <span class="chip warn">partly in RAM: slower</span>
  {:else}
    <span class="chip danger">too big for this PC</span>
  {/if}
{/snippet}

{#snippet progress()}
  <span class="state small">
    <span class="faint">{now.status}</span>
    {#if percent() !== null}
      <span class="bar loading"><span style:width="{percent()}%"></span></span>
      {percent()}% of {size(now.total)}
    {/if}
    <button class="ghost small" onclick={() => api.catalogCancel(kind)}>Cancel</button>
  </span>
{/snippet}

{#snippet variants(list: Variant[])}
  <div class="list">
    {#each list as v (v.id)}
      <span class="mono">{v.id}</span>
      <span class="small">
        <span class="faint">{about(v)}</span>
        {@render fitChip(v.fit)}
        {#each layers(v.can) as l (l.label)}<span class="chip" class:faint={l.unused} title={l.title}>{l.label}</span>{/each}
        {#if v.best}<span class="chip accent">best fit</span>{/if}
        {#if v.tested}<span class="chip" title="Tested with VODStudio">tested</span>{/if}
        {#if v.note}<span class="faint">{v.note}</span>{/if}
      </span>
      {#if have(v.id)}
        <span class="state small ok-text">on this PC</span>
      {:else if !v.installable}
        <span class="state small faint">can't install</span>
      {:else if now.id === v.id}
        {@render progress()}
      {:else}
        <span class="state"><button class="small" onclick={() => get(v.id, v.size)} disabled={!!now.id}>Download</button></span>
      {/if}
    {/each}
  </div>
{/snippet}

<h3>On this PC</h3>
{#if downloaded.length}
  <div class="list">
    {#each downloaded as m (m.id)}
      <label
        class="check"
        title={speech && m.offered && offeredCount === 1 ? "Setup needs one" : `Offered in Setup as ${kind} model`}
      >
        <input
          type="checkbox"
          checked={m.offered}
          disabled={speech && m.offered && offeredCount === 1}
          onchange={(e) => offer(m, e.currentTarget.checked)}
        />
        <span class="mono">{m.id}</span>
      </label>
      <span class="faint small">
        {[m.about, m.size ? size(m.size) : ""].filter(Boolean).join(" · ")}
        {#each layers(m.can) as l (l.label)}<span class="chip" class:faint={l.unused} title={l.title}>{l.label}</span>{/each}
      </span>
      <span class="state"><button class="ghost small" onclick={() => remove(m)}>Delete</button></span>
    {/each}
  </div>
{:else}
  <p class="faint small">None yet: download one below.</p>
{/if}

<h3>Recommended</h3>
<p class="faint small">
  {speech
    ? "Suggested to start with. Downloading one offers it in Setup."
    : kind === "vision"
      ? "Suggested for VODStudio, each with vision support, smallest first, with whether each fits this PC (nothing else running). Downloading one offers it in Setup as vision model, to try; delete it above if it doesn't suit."
      : "Suggested for VODStudio, smallest first, with whether each fits this PC (nothing else running). Downloading one offers it in Setup, to try; delete it above if it doesn't suit."}
</p>
{@render variants(recommended)}

<h3>Search</h3>
<div class="row">
  <input
    type="search"
    class="grow"
    bind:value={query}
    placeholder={speech
      ? "A model, e.g. turbo, distil or german (empty: all)"
      : kind === "vision"
        ? "A model or tag (empty: what each site lists first)"
        : "A model or tag, e.g. deepseek or qwen3.5:27b"}
    onkeydown={(e) => e.key === "Enter" && search()}
  />
  {#if sources.length > 1}
    <select class="source" value={source ?? ""} onchange={(e) => lookIn(e.currentTarget.value)} title="Where to search">
      <option value="">Both</option>
      {#each sources as s (s.source)}<option value={s.source}>{s.site}</option>{/each}
    </select>
  {/if}
  <button onclick={search} disabled={searching || (!wordless && !query.trim())}>{searching ? "Searching…" : "Search"}</button>
</div>
<p class="faint small">{hint}</p>
{#if found}
  {#if typed}
    <div class="found">
      <div class="row">
        <span class="mono">{typed}</span>
        <span class="faint small grow">as typed</span>
        {#if have(typed)}
          <span class="state small ok-text">on this PC</span>
        {:else if now.id === typed}
          {@render progress()}
        {:else}
          <button class="small" onclick={() => get(typed, null)} disabled={!!now.id}>Download</button>
        {/if}
      </div>
    </div>
  {:else if !found.length}
    <p class="faint small">Nothing found.</p>
  {/if}
  {#each found as f (f.name)}
    <div class="found">
      <div class="row">
        <button class="ghost head" onclick={() => toggle(f)} aria-expanded={opened?.name === f.name}>
          <span class="caret" class:open={opened?.name === f.name}>›</span>
          <span class="mono">{f.name}</span>
          {#if sources.length > 1}<span class="chip">{siteOf(f.source)}</span>{/if}
          {#each f.capabilities as c (c)}<span class="chip">{c}</span>{/each}
          <span class="faint small">
            {[f.parameters, f.downloads ? `${f.downloads.toLocaleString()} downloads` : "", f.note].filter(Boolean).join(" · ")}
          </span>
          {#if !f.trusted}<span class="chip warn">other uploader</span>{/if}
        </button>
        <button class="ghost small" onclick={() => attempt(() => api.openUrl(f.url))}>Page</button>
      </div>
      {#if opened?.name === f.name}
        {#if opened.variants}
          {@render variants(opened.variants)}
        {:else}
          <p class="faint small"><span class="spin">◐</span> Reading its files…</p>
        {/if}
      {/if}
    </div>
  {/each}
{/if}
{#if now.error}<div class="small danger-text">{now.error}</div>{/if}
{#if error}<div class="small danger-text">{error}</div>{/if}

<style>
  h3 {
    margin-top: 6px;
  }
  .list {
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
  .found {
    display: flex;
    flex-direction: column;
    gap: 8px;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 8px 10px;
  }
  .head {
    flex: 1;
    display: flex;
    gap: 10px;
    align-items: center;
    text-align: left;
  }
  .caret {
    display: inline-block;
    transition: transform 0.15s;
  }
  .caret.open {
    transform: rotate(90deg);
  }
  .grow {
    flex: 1;
  }
  /* As wide as its longest choice: the query gets the row. */
  .source {
    width: auto;
    flex: none;
  }
  .small {
    font-size: 12.5px;
  }
  .loading {
    display: inline-block;
    width: 110px;
  }
  .loading > span {
    display: block;
    height: 100%;
    background: linear-gradient(90deg, var(--accent), var(--accent-2));
  }
  .ok-text {
    color: var(--ok);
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
