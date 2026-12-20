<script lang="ts">
  import { api, mediaUrl, playable, type Moment, type RunOutcome } from "../lib/api";
  import { basename, clock, relative } from "../lib/format";

  let { outcome, onsetup }: { outcome: RunOutcome; onsetup: () => void } = $props();

  const s = $derived(outcome.summary);
  const canPlay = $derived(playable(s.media));
  const sep = $derived(s.output_dir.includes("\\") ? "\\" : "/");
  const join = (dir: string, name: string) => `${dir}${sep}${name}`;
  const took = $derived(s.stages.reduce((t, x) => t + x.seconds, 0));

  let filter = $state("all");
  const categories = $derived([...new Set(outcome.moments.map((m) => m.category))]);
  const list = $derived(
    outcome.moments.filter((m) => filter === "all" || m.category === filter).sort((a, b) => a.rank - b.rank),
  );

  let selected = $state<Moment | null>(null);
  let video = $state<HTMLVideoElement | null>(null);
  let piece = 0;

  const length = (m: Moment) => m.pieces.reduce((t, p) => t + p.end - p.start, 0);

  function play(m: Moment) {
    selected = m;
    piece = 0;
    seek();
  }

  function seek() {
    if (!video || !selected) return;
    video.currentTime = selected.pieces[piece].start;
    video.play().catch(() => {});
  }

  // Stop at the moment's out point; a moment in pieces plays them back to back.
  function ontimeupdate() {
    if (!video || !selected) return;
    if (video.currentTime >= selected.pieces[piece].end) {
      if (piece + 1 < selected.pieces.length) {
        piece += 1;
        seek();
      } else video.pause();
    }
  }

  function step(delta: number) {
    const i = selected ? list.indexOf(selected) : -1;
    const next = list[Math.min(list.length - 1, Math.max(0, i + delta))];
    if (next) play(next);
  }

  function onkeydown(e: KeyboardEvent) {
    if ((e.target as HTMLElement)?.tagName === "SELECT") return;
    if (e.key === "ArrowDown") {
      step(1);
      e.preventDefault();
    } else if (e.key === "ArrowUp") {
      step(-1);
      e.preventDefault();
    }
  }

  const stars = (n: number) => "★".repeat(n) + "☆".repeat(Math.max(0, 5 - n));
</script>

<svelte:window {onkeydown} />

<div class="results">
  <div class="head">
    <div>
      <h1>{basename(s.vod)}</h1>
      <div class="row wrap stats">
        <span class="chip accent">{s.moments} moments</span>
        {#if s.montage}<span class="chip">montage {clock(s.montage.airtime_s)} · {s.montage.moments} moments</span>{/if}
        <span class="chip">{s.selection.windows} windows read by {s.model.model}</span>
        <span class="chip">{s.transcript.words.toLocaleString()} words transcribed</span>
        <span class="chip">took {clock(took)}</span>
        {#if s.selection.failed_windows}<span class="chip warn">{s.selection.failed_windows} windows unanswered</span>{/if}
      </div>
    </div>
    <div class="row">
      <button onclick={onsetup}>Change settings and run again</button>
    </div>
  </div>

  <div class="folders">
    <button class="primary" onclick={() => api.openPath(s.output_dir)}>Open the output folder</button>
    <button onclick={() => api.openPath(join(s.output_dir, "Edit"))}>Edit/ (timelines)</button>
    <button onclick={() => api.openPath(join(s.output_dir, "Analysis"))}>Analysis/ (lists, transcript)</button>
    <span class="faint small path">{s.output_dir}</span>
  </div>

  <div class="body">
    <div class="list card">
      <div class="row between">
        <h2>Moments</h2>
        <select bind:value={filter} class="filter">
          <option value="all">All categories</option>
          {#each categories as c}<option value={c}>{c}</option>{/each}
        </select>
      </div>
      {#if list.length === 0}
        <p class="faint">No moments. Try a lower "lowest score kept" under Advanced, or a different model.</p>
      {/if}
      <div class="rows">
        {#each list as m (m.rank)}
          <button class="moment" class:active={selected === m} onclick={() => play(m)}>
            <span class="rank">#{m.rank}</span>
            <span class="meta">
              <span class="title">{m.title || "(untitled)"}</span>
              <span class="faint small">“{m.quote}”</span>
            </span>
            <span class="side">
              <span class="mono small">{clock(m.pieces[0].start)}</span>
              <span class="faint small">{length(m).toFixed(1)} s</span>
              <span class="chip small">{m.category}</span>
              <span class="stars" title={`score ${m.score} of 5`}>{stars(m.score)}</span>
            </span>
          </button>
        {/each}
      </div>
    </div>

    <div class="viewer card">
      {#if canPlay}
        <!-- svelte-ignore a11y_media_has_caption -->
        <video bind:this={video} src={mediaUrl(s.vod)} preload="metadata" controls {ontimeupdate}></video>
      {:else}
        <div class="noplay faint">Previews play MP4/WebM with H.264, VP9 or AV1. Your editor plays this VOD fine.</div>
      {/if}
      {#if selected}
        <div class="detail">
          <h2>#{selected.rank} {selected.title}</h2>
          <p class="quote">“{selected.quote}”</p>
          <div class="row wrap">
            {#each selected.pieces as p, i}
              <span class="chip mono">{selected.pieces.length > 1 ? `${i + 1}: ` : ""}{clock(p.start)} – {clock(p.end)}</span>
            {/each}
            <span class="chip">{selected.category}</span>
            <span class="chip">score {selected.score}/5</span>
          </div>
          <div class="row">
            <button class="small" onclick={() => step(-1)}>↑ Previous</button>
            <button class="small" onclick={() => seek()}>Replay</button>
            <button class="small" onclick={() => step(1)}>Next ↓</button>
          </div>
        </div>
      {:else}
        <p class="faint">Pick a moment to play it from the VOD (↑ ↓ to step through).</p>
      {/if}

      <div class="files">
        <h3>Files</h3>
        {#each s.outputs as f}
          <div class="row file">
            <span class="mono small">{relative(f, s.output_dir)}</span>
            <button class="ghost small" onclick={() => api.openPath(f, true)}>Show</button>
          </div>
        {/each}
      </div>
    </div>
  </div>
</div>

<style>
  .results {
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
  }
  .stats {
    margin-top: 8px;
  }
  .wrap {
    flex-wrap: wrap;
  }
  .folders {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .path {
    word-break: break-all;
  }
  .body {
    display: grid;
    grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr);
    gap: 16px;
    align-items: start;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .between {
    justify-content: space-between;
  }
  .filter {
    width: auto;
  }
  .rows {
    display: flex;
    flex-direction: column;
    gap: 6px;
    max-height: calc(100vh - 300px);
    overflow: auto;
    padding-right: 4px;
  }
  .moment {
    display: grid;
    grid-template-columns: 44px minmax(0, 1fr) auto;
    gap: 10px;
    align-items: center;
    text-align: left;
    background: var(--panel-2);
    padding: 9px 12px;
  }
  .moment.active {
    border-color: var(--accent);
    background: #241f3a;
  }
  .rank {
    font-weight: 700;
    color: var(--muted);
  }
  .meta {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 0;
  }
  .meta .small {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .title {
    font-weight: 600;
  }
  .side {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .stars {
    color: var(--warn);
    font-size: 12px;
    letter-spacing: 1px;
  }
  .viewer {
    position: sticky;
    top: 80px;
  }
  video {
    width: 100%;
    border-radius: 10px;
    background: #000;
    aspect-ratio: 16 / 9;
  }
  .noplay {
    aspect-ratio: 16 / 9;
    display: grid;
    place-items: center;
    text-align: center;
    padding: 20px;
    background: var(--panel-2);
    border-radius: 10px;
  }
  .detail {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .quote {
    color: var(--muted);
    font-style: italic;
  }
  .files {
    border-top: 1px solid var(--border);
    padding-top: 10px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .file {
    justify-content: space-between;
  }
  .small {
    font-size: 12.5px;
  }
</style>
