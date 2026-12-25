<script lang="ts">
  import LogList from "../components/LogList.svelte";
  import {
    api,
    mediaUrl,
    type LogRecord,
    type Moment,
    type RecordKind,
    type RunOutcome,
    type RunRequest,
    type Stage,
  } from "../lib/api";
  import { basename, clock, errorText, relative, stageLabels } from "../lib/format";
  import { pickSave } from "../lib/pick";

  let {
    outcome,
    onsetup,
    onrerun,
  }: { outcome: RunOutcome; onsetup: () => void; onrerun: (r: RunRequest) => void } = $props();

  const s = $derived(outcome.summary);
  // Senses the run went without (runs from before they were kept: none).
  const lost = $derived(s.lost ?? []);
  const nothingHeard = $derived(lost.some((l) => l.sense === "hear" && l.whole));
  const canPlay = $derived(outcome.playable);
  const took = $derived(s.stages.reduce((t, x) => t + x.seconds, 0));
  let openError = $state("");

  // Moments, or the log records of every run of this VOD (from the job file), filtered by stage, kind and text.
  let tab = $state<"moments" | "log">("moments");
  let find = $state("");
  let logStage = $state<Stage | "all">("all");
  let logKind = $state<RecordKind | "problems" | "all">("all");
  const runStart = (r: LogRecord) => r.kind === "start" && !r.stage;
  const runs = $derived(outcome.records.filter(runStart).length);
  const logStages = $derived(stageLabels.filter(([st]) => outcome.records.some((r) => r.stage === st)));
  const filtering = $derived(logStage !== "all" || logKind !== "all" || find.trim() !== "");
  const shownRecords = $derived.by(() => {
    const q = find.trim().toLowerCase();
    const kind = (r: LogRecord) =>
      logKind === "all" || (logKind === "problems" ? r.kind === "warning" || r.kind === "error" : r.kind === logKind);
    // Runs' headers stay, to tell runs apart; when filtering, a header with nothing under it goes.
    const kept = outcome.records.filter(
      (r) => runStart(r) || ((logStage === "all" || r.stage === logStage) && kind(r) && (!q || r.message.toLowerCase().includes(q))),
    );
    return filtering ? kept.filter((r, i) => !runStart(r) || (i + 1 < kept.length && !runStart(kept[i + 1]))) : kept;
  });
  const matching = $derived(shownRecords.filter((r) => !runStart(r)).length);

  async function exportLog() {
    openError = "";
    const to = await pickSave("Export log", s.output_dir, `${basename(s.output_dir)} log.txt`, [
      { name: "Text", extensions: ["txt"] },
    ]);
    if (!to) return;
    try {
      await api.exportLog(to, $state.snapshot(outcome.records));
    } catch (e) {
      openError = `Couldn't export log: ${errorText(e)}`;
    }
  }

  /** A category's name in these criteria (older runs' ids show as they are). */
  const label = (id: string) => s.request?.criteria.categories.find((c) => c.id === id)?.label ?? id;
  const length = (m: Moment) => m.pieces.reduce((t, p) => t + p.end - p.start, 0);

  let filter = $state("all");
  const categories = $derived([...new Set(outcome.moments.map((m) => m.category))]);

  // Highlights and the moments for review: shown apart when a run has both.
  type View = "highlights" | "review" | "all";
  const highlights = $derived(outcome.moments.filter((m) => m.highlight).length);
  const forReview = $derived(outcome.moments.length - highlights);
  const mixed = $derived(highlights > 0 && forReview > 0);
  let picked = $state<View | null>(null);
  const view = $derived<View>(picked ?? (mixed ? "highlights" : "all"));
  const askedForMontage = $derived(s.request?.outputs.some((o) => o.tier === "montage") ?? false);

  type SortKey = "rank" | "time" | "length" | "score" | "category";
  const sorts: { key: SortKey; name: string; ascending: boolean }[] = [
    { key: "rank", name: "Rank", ascending: true },
    { key: "time", name: "Time in VOD", ascending: true },
    { key: "length", name: "Length", ascending: false },
    { key: "score", name: "Score", ascending: false },
    { key: "category", name: "Category", ascending: true },
  ];
  let sortKey = $state<SortKey>("rank");
  let ascending = $state(true);
  const value: Record<Exclude<SortKey, "category">, (m: Moment) => number> = {
    rank: (m) => m.rank,
    time: (m) => m.pieces[0].start,
    length,
    score: (m) => m.score,
  };
  const list = $derived.by(() => {
    const shown = outcome.moments.filter(
      (m) => (view === "all" || (view === "highlights") === m.highlight) && (filter === "all" || m.category === filter),
    );
    return shown.sort((a, b) => {
      const d =
        sortKey === "category" ? label(a.category).localeCompare(label(b.category)) : value[sortKey](a) - value[sortKey](b);
      // Ties stay in rank order whichever way the list runs.
      return d !== 0 ? (ascending ? d : -d) : a.rank - b.rank;
    });
  });
  const perCategory = $derived(
    outcome.moments.reduce<Record<string, number>>((n, m) => ({ ...n, [m.category]: (n[m.category] ?? 0) + 1 }), {}),
  );

  function sortBy(key: SortKey) {
    sortKey = key;
    ascending = sorts.find((x) => x.key === key)!.ascending;
  }

  let selected = $state<Moment | null>(null);
  let video = $state<HTMLVideoElement | null>(null);
  let piece = 0;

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

  async function open(path: string, reveal = false) {
    openError = "";
    try {
      await api.openPath(path, reveal);
    } catch (e) {
      openError = `Couldn't open ${basename(path)}: ${errorText(e)}`;
    }
  }

  /** What a result file is and what to do with it. */
  function describe(path: string): { title: string; how: string } {
    const name = basename(path).toLowerCase();
    if (name.endsWith("_montage.xml"))
      return {
        title: "Montage timeline",
        how: "Best highlights, up to your chosen length, in VOD order. Import it into your editor: DaVinci Resolve: File › Import › Timeline; Premiere Pro: File › Import. Its cuts point at original VOD, so each can be extended.",
      };
    if (name.endsWith("_selects.xml"))
      return {
        title: "Selects timeline",
        how: "Every moment, highlights first (starred when there are moments for review too), a marker on each: a pool to build your own edit from. Import it likewise.",
      };
    if (name === "moments.md") return { title: "Moment list", how: "Times, quotes and scores, to read or share." };
    if (name === "moments.csv") return { title: "Moment list (CSV)", how: "For a spreadsheet." };
    if (name === "moments.json") return { title: "Moment list (JSON)", how: "For scripts." };
    if (name.startsWith("transcript."))
      return {
        title: `Transcript (${name.split(".").pop()?.toUpperCase()})`,
        how: name.endsWith(".srt") || name.endsWith(".vtt") ? "Subtitles; editors import them as captions." : "Everything that was said.",
      };
    return { title: basename(path), how: "" };
  }

  const stars = (n: number) => "★".repeat(n) + "☆".repeat(Math.max(0, 5 - n));
</script>

<svelte:window {onkeydown} />

<div class="results">
  <div class="head">
    <div>
      <h1>{basename(s.vod)}</h1>
      {#if lost.length}
        <div class="notice warn">
          {#each lost as l}
            <div>
              <b>{l.sense === "hear" ? "Hearing" : "Vision"} {l.whole ? "lost" : "lost in part"}:</b>
              {l.reason}. {l.effect}
            </div>
          {/each}
          <div class="faint small">Set it right in Setup and run again: answers already given are reused.</div>
        </div>
      {/if}
      <div class="row wrap stats">
        <span class="chip accent">{s.moments} moments</span>
        {#if s.request?.segment}
          <span class="chip" title="Only this part of the VOD was processed">
            part {clock(s.request.segment.start)}-{clock(s.request.segment.end)}
          </span>
        {/if}
        {#if mixed}<span class="chip">{highlights} highlights · {forReview} for review</span>{/if}
        {#if s.montage}<span class="chip">montage {clock(s.montage.airtime_s)} · {s.montage.moments} moments</span>{/if}
        {#if !s.montage && askedForMontage}
          <span class="chip warn" title="Only highlight categories go in a montage">no montage: no highlights found</span>
        {/if}
        <span class="chip">{s.selection.windows} windows read by {s.request?.model.model ?? "model"}</span>
        {#if s.selection.watched}<span class="chip">{s.selection.watched.toLocaleString()} frames watched</span>{/if}
        {#if nothingHeard}
          <span class="chip warn">nothing heard: picture watched</span>
        {:else}
          <span class="chip">{s.transcript.words.toLocaleString()} words transcribed</span>
        {/if}
        <span class="chip">took {clock(took)}</span>
        {#if s.selection.failed_windows}<span class="chip warn">{s.selection.failed_windows} windows unanswered</span>{/if}
        {#if s.selection.ungrounded?.length}
          <span class="chip" title="Picks whose quote wasn't found in transcript are dropped (log lists them).">
            {s.selection.ungrounded.length} quotes not found, dropped
          </span>
        {/if}
      </div>
    </div>
    <div class="row">
      {#if s.request}
        <button onclick={() => onrerun(s.request!)} title="Same VOD and settings; finished steps are reused">Run again (same settings)</button>
      {/if}
      <button onclick={onsetup}>Change settings and run again</button>
    </div>
  </div>

  <div class="saved notice ok small">
    {#if outcome.job_file}
      <span>
        Saved in <span class="mono">{basename(outcome.job_file)}</span>: settings, moments and log in one file. Open it
        any time from Home (Recent, or “Open saved results…”); no need to run again.
      </span>
    {:else}
      <span>Results from an older version, saved in <span class="mono">{s.output_dir}</span>.</span>
    {/if}
    <div class="row">
      {#if outcome.job_file}<button class="small" onclick={() => open(outcome.job_file!, true)}>Show job file</button>{/if}
      <button class="ghost small" onclick={() => open(s.output_dir)}>Open output folder</button>
    </div>
  </div>
  {#if openError}<div class="notice danger small">{openError}</div>{/if}

  <div class="body">
    {#if tab === "log"}
      <div class="logview card">
        <div class="row between wrap">
          <div class="seg">
            <button onclick={() => (tab = "moments")}>Moments</button>
            <button class="on">Log</button>
          </div>
          <div class="row">
            <select bind:value={logStage} class="narrow" title="Stage">
              <option value="all">All stages</option>
              {#each logStages as [st, name]}<option value={st}>{name}</option>{/each}
            </select>
            <select bind:value={logKind} class="narrow" title="Kind">
              <option value="all">All kinds</option>
              <option value="problems">Warnings and errors</option>
              <option value="note">Notes</option>
              <option value="detail">Details</option>
            </select>
            <input type="text" bind:value={find} placeholder="Find in log" class="narrow" />
            <button class="small" onclick={exportLog} disabled={!outcome.records.length}>Export log…</button>
          </div>
        </div>
        <span class="faint small">
          {outcome.records.length} records from {runs} run{runs === 1 ? "" : "s"} of this VOD{filtering ? `, ${matching} matching` : ""}.
        </span>
        <div class="loglines">
          <LogList
            records={shownRecords}
            empty={outcome.records.length ? "No records match." : "No log saved for these results."}
          />
        </div>
      </div>
    {:else}
    <div class="list card">
      <div class="row between wrap">
        <div class="seg">
          <button class="on">Moments</button>
          <button onclick={() => (tab = "log")}>Log</button>
        </div>
        <div class="row">
          <select bind:value={filter} class="narrow">
            <option value="all">All categories</option>
            {#each categories as c}<option value={c}>{label(c)} ({perCategory[c]})</option>{/each}
          </select>
          <select value={sortKey} onchange={(e) => sortBy(e.currentTarget.value as SortKey)} class="narrow" title="Sort by">
            {#each sorts as x}<option value={x.key}>Sort: {x.name}</option>{/each}
          </select>
          <button class="small" onclick={() => (ascending = !ascending)} title={ascending ? "Ascending" : "Descending"}>
            {ascending ? "↑ Ascending" : "↓ Descending"}
          </button>
        </div>
      </div>
      {#if mixed}
        <div class="seg">
          <button class:on={view === "highlights"} onclick={() => (picked = "highlights")}>★ Highlights ({highlights})</button>
          <button class:on={view === "review"} onclick={() => (picked = "review")}>For review ({forReview})</button>
          <button class:on={view === "all"} onclick={() => (picked = "all")}>All ({outcome.moments.length})</button>
        </div>
      {/if}
      {#if list.length === 0}
        <p class="faint">No moments. Try a lower "lowest score kept" under Advanced, or a different model.</p>
      {/if}
      <div class="rows">
        {#each list as m, i (m.rank)}
          {#if sortKey === "category" && (i === 0 || list[i - 1].category !== m.category)}
            <div class="group faint small">{label(m.category)} · {perCategory[m.category]}</div>
          {/if}
          <button class="moment" class:active={selected === m} onclick={() => play(m)}>
            <span class="rank">{mixed && m.highlight ? "★" : ""}#{m.rank}</span>
            <span class="meta">
              <span class="title">{m.title || "(untitled)"}</span>
              <span class="faint small">“{m.quote}”</span>
            </span>
            <span class="side">
              <span class="mono small">{clock(m.pieces[0].start)}</span>
              <span class="faint small">{length(m).toFixed(1)} s</span>
              <span class="chip small">{label(m.category)}</span>
              {#if mixed && !m.highlight}<span class="chip small review" title={m.doubt ?? ""}>for review</span>{/if}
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
            <span class="chip">{label(selected.category)}</span>
            <span class="chip">{selected.highlight ? "highlight" : "for review"}</span>
            <span class="chip">score {selected.score}/5</span>
          </div>
          {#if selected.doubt}<p class="faint small">Why for review: {selected.doubt}</p>{/if}
          <div class="row">
            <button class="small" onclick={() => step(-1)}>↑ Previous</button>
            <button class="small" onclick={() => seek()}>Replay</button>
            <button class="small" onclick={() => step(1)}>Next ↓</button>
          </div>
        </div>
      {:else}
        <p class="faint">Pick a moment to play it (↑ ↓ to step through).</p>
      {/if}

      <div class="files">
        <h3>Files</h3>
        {#if outcome.job_file}
          <div class="file">
            <div class="row between">
              <span><b>Job file</b> <span class="mono faint small">{relative(outcome.job_file, s.output_dir)}</span></span>
              <button class="ghost small" onclick={() => open(outcome.job_file!, true)}>Show in folder</button>
            </div>
            <span class="faint small">Settings, moments and log of every run: open it in VODStudio to see these results again.</span>
          </div>
        {/if}
        {#each s.outputs as f}
          {@const d = describe(f)}
          <div class="file">
            <div class="row between">
              <span><b>{d.title}</b> <span class="mono faint small">{relative(f, s.output_dir)}</span></span>
              <button class="ghost small" onclick={() => open(f, true)}>Show in folder</button>
            </div>
            {#if d.how}<span class="faint small">{d.how}</span>{/if}
          </div>
        {/each}
      </div>
    </div>
    {/if}
  </div>
</div>

<style>
  .results {
    display: flex;
    flex-direction: column;
    gap: 14px;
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
  .saved {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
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
  .narrow {
    width: auto;
  }
  .seg {
    display: flex;
    gap: 4px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 3px;
    align-self: flex-start;
  }
  .seg button {
    border: none;
    background: none;
    padding: 5px 12px;
    font-size: 13px;
  }
  .seg button.on {
    background: var(--panel-3);
    color: var(--text);
  }
  .review {
    color: var(--warn);
  }
  .logview {
    grid-column: 1 / -1;
  }
  .loglines {
    max-height: calc(100vh - 380px);
    min-height: 200px;
    overflow: auto;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    color: var(--muted);
  }
  .rows {
    display: flex;
    flex-direction: column;
    gap: 6px;
    max-height: calc(100vh - 330px);
    overflow: auto;
    padding-right: 4px;
  }
  .group {
    padding: 6px 2px 0;
    text-transform: uppercase;
    letter-spacing: 0.04em;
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
    gap: 10px;
  }
  .file {
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .small {
    font-size: 12.5px;
  }
  b {
    font-weight: 600;
  }
</style>
