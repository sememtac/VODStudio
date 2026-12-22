<script lang="ts">
  // Ollama's models: the ones it has (each offered in Setup or not, deletable) and ones to get, each with whether it
  // fits this PC, downloaded with progress.
  import { ask } from "@tauri-apps/plugin-dialog";
  import { onMount } from "svelte";
  import { api, type Fit, type ModelInfo, type SuggestedFit } from "../lib/api";
  import { errorText, size } from "../lib/format";
  import { active, loadSettings, modelPull, pullModel, sameModel, saveSettings } from "../lib/settings.svelte";

  let {
    found,
    base,
    refresh,
  }: {
    /** What Ollama has, from the connection check. */
    found: ModelInfo[];
    /** Its address; null: the default one. */
    base: string | null;
    /** Checks the connection again, which lists its models again. */
    refresh: () => Promise<void>;
  } = $props();

  let suggested = $state<SuggestedFit[]>([]);
  let error = $state("");
  let tag = $state("");
  onMount(async () => {
    try {
      suggested = await api.suggestedModels();
    } catch (e) {
      error = errorText(e);
    }
  });

  const ref = (id: string) => ({ provider: "ollama", model: id });
  const offered = (id: string) => !!active.settings?.models.some((m) => sameModel(m.model, ref(id)));
  const have = (id: string) => found.some((m) => m.id === id);
  const about = (m: ModelInfo) =>
    [m.parameters, m.quantization, m.size_bytes ? size(m.size_bytes) : ""].filter(Boolean).join(" · ");
  const fitChip = (fit: Fit) =>
    fit.fit === "gpu"
      ? { kind: "ok", text: "fits GPU" }
      : fit.fit === "split"
        ? { kind: "warn", text: "partly in RAM: slower" }
        : { kind: "danger", text: "too big for this PC" };

  async function attempt(action: () => Promise<void>) {
    error = "";
    try {
      await action();
    } catch (e) {
      error = errorText(e);
    }
  }

  /** Offers a model in Setup, or stops offering it. */
  const offer = (m: ModelInfo, on: boolean) =>
    attempt(async () => {
      if (!active.settings) return;
      const model = ref(m.id);
      const others = active.settings.models.filter((s) => !sameModel(s.model, model));
      active.settings.models = on ? [...others, { model, base_url: base, size_bytes: m.size_bytes ?? null }] : others;
      await saveSettings();
    });

  async function remove(id: string) {
    const sure = await ask(`Delete ${id} from Ollama? Getting it back means downloading it again.`, {
      title: "Delete model",
      kind: "warning",
    });
    if (!sure) return;
    await attempt(async () => {
      await api.deleteModel("ollama", base, id);
      await loadSettings();
      await refresh();
    });
  }

  /** Downloads `id`, then offers it in Setup, to try. */
  async function get(id: string) {
    if (!(await pullModel(base, id))) return;
    await refresh();
    const m = found.find((f) => f.id === id);
    if (m && !offered(id)) await offer(m, true);
    if (id === tag.trim()) tag = "";
  }

  const percent = () =>
    modelPull.completed !== null && modelPull.total ? Math.round((modelPull.completed / modelPull.total) * 100) : null;
</script>

{#snippet progress()}
  <span class="small pulling">
    <span class="faint">{modelPull.status}</span>
    {#if percent() !== null}
      <span class="bar loading"><span style:width="{percent()}%"></span></span>
      {percent()}% of {size(modelPull.total)}
    {/if}
    <button class="ghost small" onclick={() => api.cancelPull()}>Cancel</button>
  </span>
{/snippet}

{#if found.length}
  <div class="list">
    {#each found as m (m.id)}
      <label class="check" title="Offered in Setup">
        <input type="checkbox" checked={offered(m.id)} onchange={(e) => offer(m, e.currentTarget.checked)} />
        <span class="mono">{m.id}</span>
      </label>
      <span class="faint small">{about(m)}</span>
      <button class="ghost small" onclick={() => remove(m.id)}>Delete</button>
    {/each}
  </div>
{/if}

<h3>Get a model</h3>
<p class="faint small">
  Suggested for VODStudio, smallest first, with whether each fits this PC (nothing else running). Downloading one
  offers it in Setup, to try; delete it above if it doesn't suit.
</p>
<div class="list suggested">
  {#each suggested as s (s.model.id)}
    {@const chip = fitChip(s.fit)}
    <span class="mono">{s.model.id}</span>
    <span class="small">
      <span class="faint">{s.model.parameters} · {size(s.model.size)} ·</span>
      <span class="chip {chip.kind}">{chip.text}</span>
      {#if s.model.tested}<span class="chip">tried</span>{/if}
      <span class="faint">{s.model.note}</span>
    </span>
    <span class="state">
      {#if have(s.model.id)}
        <span class="small ok-text">in Ollama</span>
      {:else if modelPull.id === s.model.id}
        {@render progress()}
      {:else}
        <button class="small" onclick={() => get(s.model.id)} disabled={!!modelPull.id}>Download</button>
      {/if}
    </span>
  {/each}
</div>
<div class="row">
  <input type="text" class="grow" bind:value={tag} placeholder="Any other tag, e.g. qwen3.5:27b (see ollama.com/library)" />
  {#if modelPull.id && modelPull.id === tag.trim()}
    {@render progress()}
  {:else}
    <button onclick={() => get(tag.trim())} disabled={!tag.trim() || !!modelPull.id}>Download</button>
  {/if}
</div>
{#if modelPull.error}<div class="small danger-text">{modelPull.error}</div>{/if}
{#if error}<div class="small danger-text">{error}</div>{/if}

<style>
  .list {
    display: grid;
    grid-template-columns: max-content 1fr max-content;
    gap: 6px 14px;
    align-items: center;
  }
  .state,
  .pulling {
    display: flex;
    gap: 8px;
    align-items: center;
    justify-content: flex-end;
  }
  .grow {
    flex: 1;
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
</style>
