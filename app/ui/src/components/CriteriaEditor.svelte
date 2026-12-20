<script lang="ts">
  import { api, type AppInfo } from "../lib/api";
  import { criteriaFor, defaultCriteria, edited, newCategory, slug, type Settings } from "../lib/settings";
  import ItemList from "./ItemList.svelte";

  let { app, settings = $bindable() }: { app: AppInfo; settings: Settings } = $props();

  const isEdited = $derived(edited(settings, app));
  let confirmReset = $state(false);
  let showScale = $state(false);
  let showPrompt = $state(false);
  let promptText = $state("");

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
  <label class="field">
    <span>What to look for</span>
    <textarea
      rows="3"
      bind:value={settings.criteria.description}
      placeholder="e.g. Moments a viewer would clip: big reactions, jokes that land, anything that works without context."
    ></textarea>
  </label>

  <div class="field">
    <span>Categories <span class="faint">· the model files each moment under one of these</span></span>
    <div class="cats">
      <div class="cat head faint small">
        <span title="Highlights are ranked first and make the montage">Highlight</span>
        <span>Name</span>
        <span>What belongs here</span>
        <span></span>
      </div>
      {#each settings.criteria.categories as cat, i}
        <div class="cat">
          <label class="flag" title={cat.highlight ? "A highlight: ranked first, in the montage" : "Found for review"}>
            <input type="checkbox" bind:checked={cat.highlight} />
          </label>
          <input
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
      <button class="small" onclick={() => settings.criteria.categories.push(newCategory())}>+ Add a category</button>
      <span class="faint small">
        Checked ones are highlights: ranked first and the only ones in the montage. The others are still found, and
        listed for you to review.
      </span>
    </div>
  </div>

  <div class="grid2 lists">
    <div class="field">
      <span>Good moments <span class="faint">· what makes one worth cutting</span></span>
      <ItemList bind:items={settings.criteria.include} placeholder="e.g. the payoff lands at the end" add="+ Add" />
    </div>
    <div class="field">
      <span>Skip <span class="faint">· what to leave out</span></span>
      <ItemList bind:items={settings.criteria.exclude} placeholder="e.g. routine chatter" add="+ Add" />
    </div>
  </div>

  <label class="field">
    <span>About this VOD <b class="tip">· the biggest help for small models</b></span>
    <textarea
      rows="3"
      bind:value={settings.context}
      placeholder="Who's in it, what's going on, running jokes, names the transcript might mishear. e.g. A co-op survival game night. The host is Sam; Alex and Jordan are on voice. Running joke: the cursed shovel."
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
    <button class="ghost small" onclick={() => (showScale = !showScale)}>{showScale ? "Hide" : "Edit"} the scoring scale</button>
    <button class="ghost small" onclick={() => (showPrompt = !showPrompt)}>
      {showPrompt ? "Hide the prompt" : "See or rewrite the prompt"}
    </button>
    {#if isEdited && !confirmReset}
      <button class="ghost small" onclick={() => (confirmReset = true)}>Reset to the default criteria</button>
    {/if}
  </div>
  {#if confirmReset}
    <div class="notice warn small row wrap">
      Replace your categories, lists, scale and lengths with the defaults? Your notes about the VOD stay.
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
        Write my own criteria (the transcript format and answer rules are still added)
      </label>
      {#if settings.useCustomPrompt}
        <textarea
          rows="8"
          bind:value={settings.customPrompt}
          placeholder="Describe what to find and a strict 1-5 scale. Use the category ids listed in the prompt below; the model must answer with one of them."
        ></textarea>
      {/if}
      <span class="faint small">What the model gets:</span>
      <pre class="mono">{promptText}</pre>
    </div>
  {/if}
</div>

<style>
  .editor {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .cats {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .cat {
    display: grid;
    grid-template-columns: 64px 190px minmax(0, 1fr) 34px;
    gap: 8px;
    align-items: center;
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
  .head span:first-child {
    text-align: center;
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
</style>
