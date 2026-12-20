<script lang="ts">
  import { tick } from "svelte";
  import { api, type AppInfo } from "../lib/api";
  import { criteriaFor, defaultCriteria, edited, newCategory, slug, type Settings } from "../lib/settings";
  import ItemList from "./ItemList.svelte";

  let { app, settings = $bindable() }: { app: AppInfo; settings: Settings } = $props();

  const isEdited = $derived(edited(settings, app));
  let confirmReset = $state(false);
  let showScale = $state(false);
  let showPrompt = $state(false);
  let promptText = $state("");

  // Categories at a glance (highlights first), all of them in a dialog.
  const MAX_CHIPS = 10;
  const categories = $derived(settings.criteria.categories);
  const glance = $derived(
    categories.map((c, i) => ({ c, i })).sort((a, b) => Number(b.c.highlight) - Number(a.c.highlight)),
  );
  const highlights = $derived(categories.filter((c) => c.highlight).length);
  let dialog = $state<HTMLDialogElement | null>(null);
  let rows = $state<HTMLDivElement | null>(null);

  async function focusRow(i: number) {
    await tick();
    rows?.querySelectorAll<HTMLInputElement>("input.name")[i]?.focus();
  }

  function edit(i = 0) {
    dialog?.showModal();
    focusRow(i);
  }

  function add() {
    settings.criteria.categories.push(newCategory());
    focusRow(settings.criteria.categories.length - 1);
  }

  function reset() {
    settings.criteria = defaultCriteria(app);
    confirmReset = false;
  }

  $effect(() => {
    if (!showPrompt) return;
    api.systemPrompt(criteriaFor(settings)).then((t) => (promptText = t));
  });
</script>

<div class="editor">
  <div class="field">
    <span>Categories <span class="faint">· {categories.length}, {highlights} highlight{highlights === 1 ? "" : "s"}</span></span>
    <div class="chips">
      {#each glance.slice(0, MAX_CHIPS) as { c, i }}
        <button class="chip cat" class:accent={c.highlight} title={c.description || "No description yet"} onclick={() => edit(i)}>
          {c.highlight ? "★ " : ""}{c.label || "(unnamed)"}
        </button>
      {/each}
      {#if glance.length > MAX_CHIPS}
        <button class="chip cat" onclick={() => edit()}>+{glance.length - MAX_CHIPS} more</button>
      {/if}
    </div>
    <div class="row wrap">
      <button class="small" onclick={() => edit()}>Edit categories…</button>
      <span class="faint small">★ Highlights are ranked first and make a montage; other categories are still found, for review.</span>
    </div>
  </div>

  <label class="field">
    <span>Overall flavor <span class="faint">· optional: what every good moment shares, whatever its category</span></span>
    <textarea
      rows="2"
      bind:value={settings.criteria.description}
      placeholder="e.g. Short and self-contained, ending on a payoff; works for viewers who weren't there."
    ></textarea>
  </label>

  <div class="grid2 lists">
    <div class="field">
      <span>Good moments <span class="faint">· what makes one worth cutting</span></span>
      <ItemList bind:items={settings.criteria.include} placeholder="e.g. ends on a payoff" add="+ Add" />
    </div>
    <div class="field">
      <span>Skip <span class="faint">· what to leave out</span></span>
      <ItemList bind:items={settings.criteria.exclude} placeholder="e.g. routine chatter" add="+ Add" />
    </div>
  </div>

  <label class="field">
    <span>About this VOD <b class="tip">· biggest help for small models</b></span>
    <textarea
      rows="3"
      bind:value={settings.context}
      placeholder="Who's in it, what's going on, running jokes, names a transcript might mishear. e.g. A co-op survival game night. Sam hosts; Alex and Jordan are on voice. Running joke: a cursed shovel."
    ></textarea>
  </label>

  <div class="grid3">
    <label class="field">
      <span>Shortest moment (s)</span>
      <input type="number" min="1" max="120" step="1" bind:value={settings.criteria.min_length_s} />
    </label>
    <label class="field">
      <span>Longest moment (s)</span>
      <input type="number" min="2" max="300" step="1" bind:value={settings.criteria.max_length_s} />
    </label>
  </div>

  <div class="row wrap">
    <button class="ghost small" onclick={() => (showScale = !showScale)}>{showScale ? "Hide" : "Edit"} scoring scale</button>
    <button class="ghost small" onclick={() => (showPrompt = !showPrompt)}>
      {showPrompt ? "Hide prompt" : "See or rewrite prompt"}
    </button>
    {#if isEdited && !confirmReset}
      <button class="ghost small" onclick={() => (confirmReset = true)}>Reset to defaults</button>
    {/if}
  </div>
  {#if confirmReset}
    <div class="notice warn small row wrap">
      Replace categories, lists, scale and lengths with defaults? Notes about this VOD stay.
      <button class="small" onclick={reset}>Reset</button>
      <button class="ghost small" onclick={() => (confirmReset = false)}>Keep mine</button>
    </div>
  {/if}

  {#if showScale}
    <label class="field">
      <span>Scoring scale (1-5) <span class="faint">· strict wording keeps small models from rating everything 3+</span></span>
      <textarea rows="3" bind:value={settings.criteria.scoring}></textarea>
    </label>
  {/if}

  {#if showPrompt}
    <div class="prompt">
      <label class="check">
        <input type="checkbox" bind:checked={settings.useCustomPrompt} />
        Write my own criteria (transcript format and answer rules are still added)
      </label>
      {#if settings.useCustomPrompt}
        <textarea
          rows="8"
          bind:value={settings.customPrompt}
          placeholder="Describe what to find and a strict 1-5 scale. Use category ids from prompt below: answers must use one of them."
        ></textarea>
      {/if}
      <span class="faint small">Prompt sent to model:</span>
      <pre class="mono">{promptText}</pre>
    </div>
  {/if}
</div>

<dialog bind:this={dialog} class="cats-dialog">
  <div class="dhead">
    <h3>Categories</h3>
    <span class="faint small">{categories.length}, {highlights} highlight{highlights === 1 ? "" : "s"}</span>
    <span class="grow"></span>
    <button class="primary small" onclick={() => dialog?.close()}>Done</button>
  </div>
  <p class="faint small">
    Each moment is filed under one of these. Checked ones are highlights: ranked first, and a montage uses nothing
    else. Others are still found, and listed for review.
  </p>
  <div class="table" bind:this={rows}>
    <div class="cat-row head faint small">
      <span>Highlight</span>
      <span>Name</span>
      <span>What belongs here</span>
      <span></span>
    </div>
    {#each settings.criteria.categories as cat, i}
      <div class="cat-row">
        <label class="flag" title={cat.highlight ? "Highlight: ranked first, in montage" : "Found for review"}>
          <input type="checkbox" bind:checked={cat.highlight} />
        </label>
        <input
          class="name"
          type="text"
          value={cat.label}
          oninput={(e) => {
            cat.label = e.currentTarget.value;
            cat.id = slug(cat.label);
          }}
          placeholder="Name, e.g. Funny"
        />
        <input type="text" bind:value={cat.description} placeholder="e.g. jokes, pranks, fails" />
        <button
          class="ghost small"
          title="Remove this category"
          onclick={() => settings.criteria.categories.splice(i, 1)}
          disabled={settings.criteria.categories.length === 1}>✕</button
        >
      </div>
    {/each}
  </div>
  <div class="row">
    <button class="small" onclick={add}>+ Add a category</button>
    <span class="faint small">Anything you like: tutorials, rage, kills, cute pets, quotable lines…</span>
  </div>
</dialog>

<style>
  .editor {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .chips {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .cat {
    border: 1px solid var(--border);
    cursor: pointer;
    font-size: 12.5px;
    padding: 3px 10px;
  }
  .cat.accent {
    border-color: var(--accent);
  }
  .lists {
    align-items: start;
  }
  .tip {
    font-weight: 500;
    color: #b9a8ff;
  }
  .wrap {
    flex-wrap: wrap;
  }
  .small {
    font-size: 12.5px;
  }
  .grow {
    flex: 1;
  }
  .prompt {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  pre {
    margin: 0;
    max-height: 260px;
    overflow: auto;
    white-space: pre-wrap;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    color: var(--muted);
  }
  .cats-dialog {
    width: min(920px, 92vw);
    max-height: 84vh;
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
    display: none;
    flex-direction: column;
    gap: 12px;
  }
  .cats-dialog[open] {
    display: flex;
  }
  .cats-dialog::backdrop {
    background: rgba(0, 0, 0, 0.6);
  }
  .dhead {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .table {
    display: flex;
    flex-direction: column;
    gap: 6px;
    overflow: auto;
    max-height: 58vh;
    padding-right: 4px;
  }
  .cat-row {
    display: grid;
    grid-template-columns: 70px 200px minmax(0, 1fr) 34px;
    gap: 8px;
    align-items: center;
  }
  .cat-row.head span:first-child {
    text-align: center;
  }
  .flag {
    display: flex;
    justify-content: center;
    cursor: pointer;
  }
  .flag input {
    width: 17px;
    height: 17px;
    accent-color: var(--accent);
    cursor: pointer;
  }
</style>
