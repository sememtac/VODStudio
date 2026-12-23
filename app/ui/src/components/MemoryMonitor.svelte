<script lang="ts">
  import { onMount } from "svelte";
  import { api } from "../lib/api";
  import { errorText } from "../lib/format";
  import { gb, memory, pollMemory, watchMemory } from "../lib/memory.svelte";
  import { providerOf, runtimeName } from "../lib/providers.svelte";

  // The status bar along the bottom of every screen: memory in use, where a run takes it, the total, and what
  // VODStudio and its model runtime hold. Details open upward.
  const MB = 1024 * 1024;
  let open = $state(false);
  let unloading = $state("");
  let unloadError = $state("");

  onMount(() => watchMemory());

  const reading = $derived(memory.reading);
  const res = $derived(reading?.resources ?? null);
  const gpu = $derived(res?.gpus.reduce<(typeof res.gpus)[0] | null>((a, g) => (!a || g.total_mb > a.total_mb ? g : a), null) ?? null);
  const ramUsed = $derived(res ? res.ram_total_mb - res.ram_available_mb : 0);
  const loaded = $derived(reading?.loaded ?? []);
  const appMb = $derived(reading?.app_mb ?? 0);

  // Where usage is headed: what's in use now, plus what a run still has to load (its heaviest phase still to come,
  // less what that phase already holds).
  const ahead = $derived(memory.plan.filter((p) => !memory.done.includes(p.stage)));
  const heldVram = $derived(loaded.reduce((t, m) => t + m.vram_bytes / MB, 0));
  const heldRam = $derived(loaded.reduce((t, m) => t + (m.size_bytes - m.vram_bytes) / MB, 0) + appMb);
  const peakRam = $derived(Math.max(0, ...ahead.map((p) => p.ram_mb)));
  const peakVram = $derived(Math.max(0, ...ahead.map((p) => p.vram_mb)));
  const ramTarget = $derived(Math.min(res?.ram_total_mb ?? 0, ramUsed + Math.max(0, peakRam - heldRam)));
  const vramTarget = $derived(gpu ? Math.min(gpu.total_mb, gpu.used_mb + Math.max(0, peakVram - heldVram)) : 0);
  const roomRam = $derived(res ? res.ram_total_mb - Math.max(ramUsed, ramTarget) : 0);
  const roomVram = $derived(gpu ? gpu.total_mb - Math.max(gpu.used_mb, vramTarget) : 0);

  const level = (used: number, total: number) =>
    !total ? "" : used / total > 0.9 ? "danger" : used / total > 0.75 ? "warn" : "ok";
  const pct = (part: number, total: number) => (total ? Math.min(100, (part / total) * 100) : 0);
  const runtime = $derived(memory.provider ? runtimeName(memory.provider, memory.baseUrl) : "model runtime");
  /** Its runtime says which models it holds. */
  const says = $derived(!!providerOf(memory.provider)?.installs);

  async function unload(id: string) {
    unloading = id;
    unloadError = "";
    try {
      await api.unloadModel(memory.provider, memory.baseUrl, id);
      await pollMemory();
    } catch (e) {
      unloadError = errorText(e);
    } finally {
      unloading = "";
    }
  }

  function onkeydown(e: KeyboardEvent) {
    if (e.key === "Escape") open = false;
  }
</script>

<svelte:window {onkeydown} />

<div class="bar-row">
  {#if res}
    <div class="meter" title="RAM in use, where a run takes it (white mark) and total">
      <span class="faint">RAM</span>
      <span class="track">
        <span class="used {level(ramTarget, res.ram_total_mb)}" style={`width: ${pct(ramUsed, res.ram_total_mb)}%`}></span>
        {#if ramTarget > ramUsed}<span class="target" style={`left: ${pct(ramTarget, res.ram_total_mb)}%`}></span>{/if}
      </span>
      <span class="mono">{gb(ramUsed)}<span class="faint"> / {gb(res.ram_total_mb)}</span></span>
      {#if ahead.length}<span class="faint">· run peak ~{gb(ramTarget)}</span>{/if}
    </div>
    {#if gpu}
      <div class="meter" title={`${gpu.name}: memory in use, where a run takes it (white mark) and total`}>
        <span class="faint">GPU</span>
        <span class="track">
          <span class="used {level(vramTarget, gpu.total_mb)}" style={`width: ${pct(gpu.used_mb, gpu.total_mb)}%`}></span>
          {#if vramTarget > gpu.used_mb}<span class="target" style={`left: ${pct(vramTarget, gpu.total_mb)}%`}></span>{/if}
        </span>
        <span class="mono">{gb(gpu.used_mb)}<span class="faint"> / {gb(gpu.total_mb)}</span></span>
        {#if ahead.length}<span class="faint">· run peak ~{gb(vramTarget)}</span>{/if}
      </div>
    {/if}
    <span class="faint">VODStudio <span class="mono">{gb(appMb)}</span></span>
    {#each loaded as m}
      <span class="model">
        <span class="faint">{runtime}:</span> {m.id} <span class="mono faint">{gb(m.size_bytes / MB)}</span>
        <button class="small" onclick={() => unload(m.id)} disabled={!!unloading}>{unloading === m.id ? "Unloading…" : "Unload"}</button>
      </span>
    {/each}
    <span class="spacer"></span>
    <span class="room" title="What's left for other programs (at a run's peak when one is planned or running)">
      Room left: <b class="mono">{gb(Math.max(0, roomRam))}</b> RAM{#if gpu} · <b class="mono">{gb(Math.max(0, roomVram))}</b> GPU{/if}
    </span>
    <button class="ghost small" onclick={() => (open = !open)}>{open ? "Details ▾" : "Details ▴"}</button>
  {:else}
    <span class="faint">Reading memory…</span>
  {/if}

  {#if open && res}
    <div class="panel">
      <div class="row between">
        <h3>Memory</h3>
        <span class="faint small">live, every 3 s</span>
      </div>
      <table>
        <thead>
          <tr><th></th><th>In use</th><th>Run takes it to</th><th>Total</th><th>Free now</th></tr>
        </thead>
        <tbody>
          <tr>
            <td>RAM</td>
            <td class="mono">{gb(ramUsed)}</td>
            <td class="mono {level(ramTarget, res.ram_total_mb)}">{ahead.length ? `~${gb(ramTarget)}` : "—"}</td>
            <td class="mono">{gb(res.ram_total_mb)}</td>
            <td class="mono">{gb(res.ram_available_mb)}</td>
          </tr>
          {#if gpu}
            <tr>
              <td title={gpu.name}>GPU</td>
              <td class="mono">{gb(gpu.used_mb)}</td>
              <td class="mono {level(vramTarget, gpu.total_mb)}">{ahead.length ? `~${gb(vramTarget)}` : "—"}</td>
              <td class="mono">{gb(gpu.total_mb)}</td>
              <td class="mono">{gb(gpu.total_mb - gpu.used_mb)}</td>
            </tr>
          {/if}
        </tbody>
      </table>
      {#if gpu}<p class="faint small">{gpu.name}</p>{:else}<p class="faint small">No NVIDIA GPU seen; models run from RAM (or a GPU this can't measure).</p>{/if}

      {#if memory.plan.length}
        <div class="block">
          <span class="label">What a run needs (about)</span>
          {#each memory.plan as p}
            <div class="row between small" class:finished={memory.done.includes(p.stage)}>
              <span>{p.label}: {p.what}{memory.done.includes(p.stage) ? " (done, freed)" : ""}</span>
              <span class="mono">
                {p.vram_mb >= 50 ? `${gb(p.vram_mb)} GPU` : ""}{p.vram_mb >= 50 && p.ram_mb >= 50 ? " + " : ""}{p.ram_mb >= 50 ? `${gb(p.ram_mb)} RAM` : ""}
              </span>
            </div>
          {/each}
        </div>
      {/if}

      <div class="block">
        <span class="label">Held by VODStudio and its model</span>
        <div class="row between small"><span>VODStudio (speech model runs inside it)</span><span class="mono">{gb(appMb)}</span></div>
        {#each loaded as m}
          <div class="row between small">
            <span>{m.id} <span class="faint">in {runtime}{m.vram_bytes ? `, ${gb(m.vram_bytes / MB)} on GPU` : ""}</span></span>
            <span class="mono">{gb(m.size_bytes / MB)}</span>
          </div>
        {/each}
        {#if !loaded.length && says && !reading?.loaded_error}
          <span class="faint small">No model loaded in {runtime}; VODStudio unloads its model when done with it.</span>
        {/if}
        {#if reading?.loaded_error && says}
          <span class="faint small">Can't see {runtime}'s models: {reading.loaded_error}</span>
        {/if}
      </div>
    </div>
  {/if}
  {#if unloadError}<span class="small danger-text">{unloadError}</span>{/if}
</div>

<style>
  .bar-row {
    position: relative;
    display: flex;
    align-items: center;
    gap: 18px;
    padding: 7px 22px;
    font-size: 12.5px;
    flex-wrap: wrap;
  }
  .meter {
    display: flex;
    align-items: center;
    gap: 7px;
  }
  .track {
    position: relative;
    width: 110px;
    height: 7px;
    border-radius: 99px;
    background: var(--panel-3);
  }
  .used {
    position: absolute;
    left: 0;
    top: 0;
    bottom: 0;
    border-radius: 99px;
    background: var(--ok);
    transition: width 0.4s;
  }
  .used.warn {
    background: var(--warn);
  }
  .used.danger {
    background: var(--danger);
  }
  .target {
    position: absolute;
    top: -3px;
    bottom: -3px;
    width: 2px;
    background: var(--text);
    border-radius: 2px;
    transform: translateX(-1px);
  }
  .model {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .spacer {
    flex: 1;
  }
  .room b {
    font-weight: 600;
  }
  .panel {
    position: absolute;
    right: 16px;
    bottom: calc(100% + 8px);
    width: 470px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    box-shadow: 0 -12px 30px rgba(0, 0, 0, 0.45);
    z-index: 30;
  }
  .between {
    justify-content: space-between;
  }
  table {
    border-collapse: collapse;
    font-size: 12.5px;
    width: 100%;
  }
  th {
    font-weight: 500;
    color: var(--faint);
    text-align: right;
    padding: 0 0 4px 8px;
  }
  td {
    text-align: right;
    padding: 3px 0 3px 8px;
  }
  td:first-child {
    text-align: left;
    padding-left: 0;
  }
  td.warn {
    color: var(--warn);
  }
  td.danger {
    color: var(--danger);
  }
  .block {
    display: flex;
    flex-direction: column;
    gap: 5px;
    border-top: 1px solid var(--border);
    padding-top: 10px;
    font-size: 13px;
  }
  .label {
    color: var(--muted);
    font-size: 12px;
  }
  .small {
    font-size: 12.5px;
  }
  .finished {
    color: var(--faint);
  }
  .danger-text {
    color: var(--danger);
  }
</style>
