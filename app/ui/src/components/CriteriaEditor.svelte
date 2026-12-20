<script lang="ts">
  import { api, type AppInfo } from "../lib/api";
  import { criteriaFor, edited, newCategory, presetById, slug, usePreset, type Settings } from "../lib/settings";

  let { app, settings = $bindable() }: { app: AppInfo; settings: Settings } = $props();

  const isEdited = $derived(edited(settings, app));
  /** A preset waiting for "replace your edits?". */
  let replacing = $state<string | null>(null);
  let showScale = $state(false);
  let showPrompt = $state(false);
  let promptText = $state("");

  function pick(id: string) {
    replacing = null;
    if (id === settings.presetId && !isEdited) return;
    if (isEdited) replacing = id;
    else usePreset(settings, presetById(app, id));
  }

  function replace() {
    if (replacing) usePreset(settings, presetById(app, replacing));
    replacing = null;
  }

  // Lists are edited one item per line and kept as typed; blank lines are dropped when a run starts.
  const lines = (xs: string[]) => xs.join("\n");

  $effect(() => {
    if (!showPrompt) return;
    api.systemPrompt(criteriaFor(settings)).then((t) => (promptText = t));
  });
</script>

<div class="editor">
  <div class="field">
    <span>Start from</span>
    <div class="presets">
      {#each app.presets as p}
        <button class="preset" class:selected={p.id === settings.presetId} onclick={() => pick(p.id)}>
          <span class="pname">
            {p.name}
            {#if p.id === settings.presetId && isEdited}<span class="chip accent">edited</span>{/if}
          </span>
          <span class="pdesc muted">{p.categories.map((c) => c.label).join(" · ")}</span>
        </button>
      {/each}
    </div>
    {#if replacing}
      <div class="notice warn small row wrap">
        Replace your edits with “{presetById(app, replacing).name}”?
        <button class="small" onclick={replace}>Replace</button>
        <button class="ghost small" onclick={() => (replacing = null)}>Keep mine</button>
      </div>
    {:else if isEdited}
      <div class="row">
        <span class="faint small">Your changes are kept between launches.</span>
        <button class="ghost small" onclick={() => usePreset(settings, presetById(app, settings.presetId))}>
          Undo my changes
        </button>
      </div>
    {/if}
  </div>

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
      {#each settings.criteria.categories as cat, i}
        <div class="cat">
          <input
            type="text"
            value={cat.label}
            oninput={(e) => {
              cat.label = e.currentTarget.value;
              cat.id = slug(cat.label);
            }}
            placeholder="Name, e.g. Funny"
          />
          <input type="text" bind:value={cat.description} placeholder="What belongs here, e.g. jokes, pranks, fails" />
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
      <span class="faint small">Anything you like: tutorials, rage, kills, cute pets, quotable lines…</span>
    </div>
  </div>

  <div class="grid2">
    <label class="field">
      <span>Good moments <span class="faint">· one per line</span></span>
      <textarea
        rows="4"
        bind:value={() => lines(settings.criteria.include), (v) => (settings.criteria.include = v.split("\n"))}
        placeholder="the payoff lands at the end&#10;works with no context"
      ></textarea>
    </label>
    <label class="field">
      <span>Skip <span class="faint">· one per line</span></span>
      <textarea
        rows="4"
        bind:value={() => lines(settings.criteria.exclude), (v) => (settings.criteria.exclude = v.split("\n"))}
        placeholder="mean-spirited jokes&#10;routine chatter"
      ></textarea>
    </label>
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
    <label class="field">
      <span>Name <span class="faint">· shown in the results</span></span>
      <input type="text" bind:value={settings.criteria.name} />
    </label>
  </div>

  <div class="row wrap">
    <button class="ghost small" onclick={() => (showScale = !showScale)}>{showScale ? "Hide" : "Edit"} the scoring scale</button>
    <button class="ghost small" onclick={() => (showPrompt = !showPrompt)}>
      {showPrompt ? "Hide the prompt" : "See or rewrite the prompt"}
    </button>
  </div>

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
  .presets {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 10px;
  }
  .preset {
    text-align: left;
    display: flex;
    flex-direction: column;
    gap: 4px;
    padding: 10px 12px;
    background: var(--panel-2);
    border-radius: 10px;
  }
  .preset.selected {
    border-color: var(--accent);
    background: #241f3a;
  }
  .pname {
    font-weight: 600;
    display: flex;
    gap: 6px;
    align-items: center;
    flex-wrap: wrap;
  }
  .pdesc {
    font-size: 12.5px;
  }
  .cats {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .cat {
    display: grid;
    grid-template-columns: 190px minmax(0, 1fr) auto;
    gap: 8px;
    align-items: center;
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
