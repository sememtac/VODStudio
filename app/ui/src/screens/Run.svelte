<script lang="ts">
  import { onDestroy, onMount } from "svelte";
  import LogList from "../components/LogList.svelte";
  import {
    api,
    type JobEvent,
    type LogRecord,
    type MediaInfo,
    type RunOutcome,
    type RunRequest,
    type Stage,
  } from "../lib/api";
  import { basename, clock, errorText, stageLabels, stem } from "../lib/format";
  import { memory, type PhaseStage } from "../lib/memory.svelte";
  import { pickSave } from "../lib/pick";

  let {
    request,
    media,
    onfinished,
    onback,
  }: { request: RunRequest; media: MediaInfo; onfinished: (o: RunOutcome) => void; onback: () => void } = $props();

  type State = "pending" | "running" | "done" | "skipped" | "failed";
  interface Row {
    stage: Stage;
    label: string;
    state: State;
    fraction: number;
    detail: string;
    started: number;
    seconds: number;
    /** What the step did, a line each (chunks transcribed, windows judged, files written). */
    details: string[];
    open: boolean;
    /** The user opened or closed it: leave it that way. */
    toggled: boolean;
    /** Recent (seconds, fraction) readings, for the time left. */
    samples: { t: number; f: number }[];
    /** Seconds left as of `etaAt`. */
    eta: number | null;
    etaAt: number;
  }

  const MAX_DETAILS = 2000;

  let rows = $state<Row[]>([]);
  /** Notes and warnings for the user. */
  let notes = $state<LogRecord[]>([]);
  /** The last lines recognized, newest last. */
  let heard = $state<{ start: number; text: string }[]>([]);
  let status = $state<"running" | "stopping" | "stopped" | "failed">("running");
  let error = $state("");
  let now = $state(Date.now() / 1000);
  let startedAt = 0;
  let timer: ReturnType<typeof setInterval> | undefined;
  let showSettings = $state(true);

  let outputDir = $state("");
  /** The run's log records as they're written (also saved in the job file). */
  let records = $state<LogRecord[]>([]);
  let showLog = $state(false);
  let logError = $state("");
  const MAX_LOG = 20000;

  function reset() {
    rows = stageLabels.map(([stage, label]) => ({
      stage,
      label,
      state: "pending",
      fraction: 0,
      detail: "",
      started: 0,
      seconds: 0,
      details: [],
      open: false,
      toggled: false,
      samples: [],
      eta: null,
      etaAt: 0,
    }));
    notes = [];
    heard = [];
    records = [];
    logError = "";
    error = "";
    status = "running";
    startedAt = Date.now() / 1000;
    now = startedAt;
    memory.done = [];
  }

  function row(stage: Stage) {
    return rows.find((r) => r.stage === stage);
  }

  /** Time left from the median of recent progress rates: robust to a resumed step replaying earlier answers in a
   *  blink and to the pause while a model loads, which both throw off an average since the step started. */
  function track(r: Row, f: number) {
    const t = Date.now() / 1000;
    const last = r.samples[r.samples.length - 1];
    if (last && t - last.t < 1) return;
    r.samples.push({ t, f });
    if (r.samples.length > 12) r.samples.shift();
    const rates: number[] = [];
    for (let i = 1; i < r.samples.length; i++) {
      const [a, b] = [r.samples[i - 1], r.samples[i]];
      if (b.t > a.t && b.f >= a.f) rates.push((b.f - a.f) / (b.t - a.t));
    }
    if (rates.length < 3) return;
    rates.sort((x, y) => x - y);
    const rate = rates[Math.floor(rates.length / 2)];
    r.eta = rate > 0 ? (1 - f) / rate : null;
    r.etaAt = t;
  }

  function left(r: Row): number | null {
    return r.eta === null ? null : Math.max(0, r.eta - (now - r.etaAt));
  }

  function onEvent(e: JobEvent) {
    switch (e.event) {
      case "record":
        onRecord(e);
        break;
      case "progress": {
        const r = row(e.stage);
        if (r) {
          Object.assign(r, { state: "running", fraction: e.fraction, detail: e.detail ?? r.detail });
          track(r, e.fraction);
        }
        break;
      }
      case "heard":
        heard = [...heard.slice(-7), { start: e.start, text: e.text }];
        break;
    }
  }

  /** A record of what the run did: it moves the steps along and goes in the log. */
  function onRecord(rec: LogRecord) {
    records.push(rec);
    if (records.length > MAX_LOG) records.shift();
    const r = rec.stage ? row(rec.stage) : undefined;
    switch (rec.kind) {
      case "start":
        if (r) {
          Object.assign(r, { state: "running", started: Date.now() / 1000, fraction: 0, detail: "", samples: [], eta: null });
          if (!r.toggled) r.open = true;
        }
        break;
      case "done":
        if (r) {
          // A step can fail and the run go on without what it would have made (a sense lost).
          const failed = (rec.data as { failed?: boolean } | null | undefined)?.failed === true;
          Object.assign(r, { state: failed ? "failed" : "done", fraction: 1, seconds: Date.now() / 1000 - r.started, eta: null });
          if (!r.toggled) r.open = false;
          if (r.stage === "transcribe" || r.stage === "select") memory.done = [...memory.done, r.stage as PhaseStage];
        } else if (!rec.stage) {
          // The run finished: steps it didn't need are skipped.
          for (const x of rows) if (x.state === "pending") x.state = "skipped";
        }
        break;
      case "detail":
        if (r) {
          r.details.push(rec.message);
          if (r.details.length > MAX_DETAILS) r.details.shift();
        }
        break;
      case "note":
      case "warning":
        notes = [...notes, rec];
        break;
    }
  }

  async function go() {
    reset();
    clearInterval(timer);
    timer = setInterval(() => (now = Date.now() / 1000), 1000);
    try {
      const outcome = await api.startRun(request, onEvent);
      clearInterval(timer);
      onfinished(outcome);
    } catch (e) {
      clearInterval(timer);
      const text = errorText(e);
      for (const r of rows) if (r.state === "running") r.state = "pending";
      if (text === "cancelled") status = "stopped";
      else {
        status = "failed";
        error = text;
        showLog = true;
      }
    }
  }

  async function stop() {
    status = "stopping";
    await api.cancelRun();
  }

  async function exportLog() {
    logError = "";
    const name = `${basename(outputDir) || stem(media.path)} log.txt`;
    const to = await pickSave("Export log", outputDir, name, [{ name: "Text", extensions: ["txt"] }]);
    if (!to) return;
    try {
      await api.exportLog(to, $state.snapshot(records));
    } catch (e) {
      logError = errorText(e);
    }
  }

  function toggle(r: Row) {
    r.open = !r.open;
    r.toggled = true;
  }

  /** Keeps a scrolling box pinned to its newest line unless the user scrolled up to read. */
  function pinned(node: HTMLElement) {
    let stick = true;
    const onscroll = () => (stick = node.scrollHeight - node.scrollTop - node.clientHeight < 24);
    const observer = new MutationObserver(() => {
      if (stick) node.scrollTop = node.scrollHeight;
    });
    node.addEventListener("scroll", onscroll);
    observer.observe(node, { childList: true, subtree: true });
    node.scrollTop = node.scrollHeight;
    return {
      destroy() {
        observer.disconnect();
        node.removeEventListener("scroll", onscroll);
      },
    };
  }

  onMount(() => {
    api.outputDir(request.vod, request.job_name, request.output_base, request.segment).then((d) => (outputDir = d));
    go();
  });
  onDestroy(() => clearInterval(timer));

  const current = $derived(rows.find((r) => r.state === "running"));
  const currentLeft = $derived(current ? left(current) : null);
  const elapsed = $derived(Math.max(0, now - startedAt));

  // The settings, in words.
  const c = $derived(request.criteria);
  const strategy = $derived(request.strategy.kind === "window_judge" ? request.strategy : null);
  const outputs = $derived(
    request.outputs.map((o) => {
      switch (o.tier) {
        case "montage":
          return `Montage ${clock(o.target_s)}${o.bumper.source.kind === "file" ? ` with bumper ${basename(o.bumper.source.path)}` : ""}`;
        case "selects":
          return `Selects (${o.gap_s} s gaps)`;
        case "text":
          return `Moment list (${o.format})`;
        case "transcript":
          return `Transcript (${o.format})`;
      }
    }),
  );
  const languages: Record<string, string> = { "": "detected" };
  const span = (s: number) => (s % 60 === 0 ? `${s / 60} min` : `${s} s`);
</script>

<div class="run">
  <div class="head">
    <div>
      <h1>{status === "stopped" ? "Stopped" : status === "failed" ? "Something went wrong" : "Working on it"}</h1>
      <p class="muted">
        {basename(media.path)} · {request.segment
          ? `${clock(request.segment.start)}-${clock(request.segment.end)} of ${clock(media.duration_s)}`
          : clock(media.duration_s)} · {request.model.model}
      </p>
    </div>
    <div class="right">
      <div class="times">
        <span class="elapsed mono">{clock(elapsed)}</span>
        <span class="faint small">
          {#if status === "running" && current}
            {#if currentLeft === null}{current.label}: working out time left…{:else if currentLeft < 1}{current.label}: finishing…{:else}{current.label}: about {clock(currentLeft)} left{/if}
          {:else}elapsed{/if}
        </span>
      </div>
      <button class="ghost" onclick={() => (showLog = !showLog)}>{showLog ? "Hide log" : "Log"}</button>
      {#if status === "running"}
        <button class="danger" onclick={stop}>Stop</button>
      {:else if status === "stopping"}
        <button disabled>Stopping…</button>
      {/if}
    </div>
  </div>

  <div class="body">
    <div class="col">
      <div class="stages">
        {#each rows as r}
          <div class="stage" class:running={r.state === "running"} class:done={r.state === "done"} class:skipped={r.state === "skipped"} class:failed={r.state === "failed"}>
            <button class="line" onclick={() => toggle(r)} disabled={!r.details.length && r.state !== "running" && !(r.stage === "transcribe" && heard.length)}>
              <span class="icon">
                {#if r.state === "done"}✓{:else if r.state === "failed"}!{:else if r.state === "running"}<span class="spin">◐</span>{:else if r.state === "skipped"}–{:else}·{/if}
              </span>
              <span class="label">{r.label}</span>
              <span class="faint small status">
                {#if r.state === "done"}{r.seconds < 1 ? "<1 s" : clock(r.seconds)}{:else if r.state === "failed"}failed: run goes on without it{:else if r.state === "skipped"}not needed{:else if r.state === "running"}{Math.round(r.fraction * 100)}%{#if left(r) !== null && left(r)! >= 1} · about {clock(left(r)!)} left{/if}{/if}
              </span>
              <span class="chev faint">{r.details.length || r.state === "running" ? (r.open ? "▾" : "▸") : ""}</span>
            </button>
            {#if r.state === "running"}
              <div class="bar"><div style={`width: ${Math.max(2, r.fraction * 100)}%`}></div></div>
              {#if r.detail}<span class="faint small indent">{r.detail}</span>{/if}
            {/if}
            {#if r.open}
              {#if r.details.length}
                <div class="details mono" use:pinned>
                  {#each r.details as d}<div>{d}</div>{/each}
                </div>
              {:else if r.state === "running"}
                <span class="faint small indent">Nothing to report yet.</span>
              {/if}
              {#if r.stage === "transcribe" && heard.length}
                <div class="heard">
                  <span class="faint small">Latest lines</span>
                  {#each heard as h}
                    <div class="small"><span class="mono faint">{clock(h.start)}</span> {h.text}</div>
                  {/each}
                </div>
              {/if}
            {/if}
          </div>
        {/each}
      </div>

      {#if current?.stage === "select"}
        <p class="faint small">
          Model reads transcript {strategy ? span(strategy.window_s) : "a stretch"} at a time; first request also loads
          it, which can take a minute.
        </p>
      {/if}

      {#if showLog}
        <div class="logbox card">
          <div class="row between">
            <h3>Log <span class="faint small">{records.length} records · also saved in job file</span></h3>
            <button class="small" onclick={exportLog} disabled={!records.length}>Export log…</button>
          </div>
          {#if logError}<span class="small danger-text">{logError}</span>{/if}
          <div class="loglines" use:pinned>
            <LogList {records} empty="No records yet." />
          </div>
        </div>
      {/if}

      {#if notes.length}
        <div class="notes">
          {#each notes as n}<p class="small" class:warn={n.kind === "warning"}>{n.message}</p>{/each}
        </div>
      {/if}

      {#if status === "stopped" || status === "failed"}
        <div class="notice {status === 'failed' ? 'danger' : 'warn'}">
          {#if status === "failed"}<p class="mono">{error}</p>{/if}
          <p class="muted">
            Finished steps are kept in output folder's Work/: running again picks up where this stopped. Log has details.
          </p>
          <div class="row">
            <button class="primary" onclick={go}>{status === "stopped" ? "Resume" : "Try again"}</button>
            <button onclick={onback}>Back to setup</button>
            {#if !showLog}<button class="ghost" onclick={() => (showLog = true)}>Show log</button>{/if}
          </div>
        </div>
      {/if}
    </div>

    <aside class="settings card">
      <button class="ghost head2" onclick={() => (showSettings = !showSettings)}>
        <h3>Settings for this run</h3>
        <span class="faint">{showSettings ? "▾" : "▸"}</span>
      </button>
      {#if showSettings}
        <div class="group">
          <span class="key">Finds</span>
          {#if request.name}<span>{request.name}</span>{/if}
          <div class="row wrap">
            {#each c.categories as cat}
              <span class="chip" class:accent={cat.highlight} title={`${cat.highlight ? "Highlight" : "For review"}: ${cat.description}`}>
                {cat.highlight ? "★ " : ""}{cat.label}
              </span>
            {/each}
          </div>
          {#if c.custom_prompt}<span class="faint small">Uses its own prompt.</span>{/if}
          <span class="small">{c.min_length_s}-{c.max_length_s} s moments · score {request.rank.min_score}+ kept · merged within {request.rank.dedupe_s} s</span>
        </div>
        <div class="group">
          <span class="key">Part of VOD</span>
          <span class="small">
            {request.segment
              ? `${clock(request.segment.start)}-${clock(request.segment.end)} (${clock(request.segment.end - request.segment.start)})`
              : `Whole VOD (${clock(media.duration_s)})`}
          </span>
        </div>
        <div class="group">
          <span class="key">About this VOD</span>
          <span class="small clamp">{c.context || "—"}</span>
        </div>
        <div class="group">
          <span class="key">Model</span>
          <span>{request.model.provider}/{request.model.model}</span>
          <span class="faint small">{request.base_url ?? "default address"} · temperature {request.temperature}</span>
          {#if strategy}
            <span class="small">{strategy.window_s} s windows every {strategy.hop_s} s · {strategy.picks_per_window} pick{strategy.picks_per_window === 1 ? "" : "s"} each</span>
          {/if}
        </div>
        <div class="group">
          <span class="key">Transcript</span>
          {#if request.transcript}
            <span class="small">{basename(request.transcript)}</span>
          {:else}
            <span class="small">
              whisper {request.speech.model} · language {languages[request.speech.language ?? ""] ?? request.speech.language}
              · {request.speech.use_gpu ? "GPU if built for it" : "CPU"}{request.speech.vocabulary.length ? ` · ${request.speech.vocabulary.length} names and words to expect` : ""}
            </span>
            <span class="faint small">An earlier run's transcript in Work/ is reused.</span>
          {/if}
        </div>
        <div class="group">
          <span class="key">Cuts</span>
          <span class="small">{request.trim.lead_in_s} s before quote, {request.trim.tail_s} s after · {request.trim.min_len_s}-{request.trim.max_len_s} s</span>
        </div>
        <div class="group">
          <span class="key">Outputs</span>
          {#each outputs as o}<span class="small">{o}</span>{/each}
        </div>
        <div class="group">
          <span class="key">Output folder</span>
          <span class="small path">{outputDir}</span>
          {#if outputDir}<button class="ghost small" onclick={() => api.openPath(outputDir)}>Open it</button>{/if}
        </div>
      {/if}
    </aside>
  </div>
</div>

<style>
  .run {
    max-width: 1180px;
    margin: 10px auto;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .head {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 12px;
  }
  .right {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .times {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
  }
  .elapsed {
    font-size: 18px;
    color: var(--muted);
  }
  .body {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 340px;
    gap: 16px;
    align-items: start;
  }
  .col {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .stages {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 4px 0;
  }
  .stage {
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 10px 16px;
    border-bottom: 1px solid #262236;
    color: var(--faint);
  }
  .stage:last-child {
    border-bottom: none;
  }
  .stage.running,
  .stage.done,
  .stage.failed {
    color: var(--text);
  }
  .stage.failed .icon {
    color: var(--warn);
  }
  .stage.running {
    background: #1e1a2c;
  }
  .line {
    display: grid;
    grid-template-columns: 20px minmax(0, 1fr) auto 14px;
    gap: 12px;
    align-items: center;
    background: none;
    border: none;
    padding: 2px 0;
    text-align: left;
    color: inherit;
  }
  .line:disabled {
    cursor: default;
    opacity: 1;
  }
  .icon {
    text-align: center;
    font-weight: 700;
  }
  .stage.done .icon {
    color: var(--ok);
  }
  .stage.running .icon {
    color: var(--accent);
  }
  .spin {
    display: inline-block;
    animation: spin 1.2s linear infinite;
  }
  @keyframes spin {
    to {
      transform: rotate(360deg);
    }
  }
  .label {
    font-weight: 500;
  }
  .bar,
  .indent {
    margin-left: 32px;
  }
  .details {
    margin-left: 32px;
    max-height: 220px;
    overflow: auto;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 12px;
    color: var(--muted);
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .heard {
    margin-left: 32px;
    display: flex;
    flex-direction: column;
    gap: 3px;
    color: var(--muted);
  }
  .small {
    font-size: 12.5px;
  }
  .notes {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 14px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    color: var(--muted);
  }
  .notice {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .between {
    justify-content: space-between;
  }
  .loglines {
    max-height: 340px;
    overflow: auto;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    color: var(--muted);
  }
  .notes .warn {
    color: var(--warn);
  }
  .danger-text {
    color: var(--danger);
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 12px 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .settings {
    position: sticky;
    top: 80px;
  }
  .head2 {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border: none;
    padding: 0;
    background: none;
  }
  .group {
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 13px;
  }
  .key {
    color: var(--faint);
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .wrap {
    flex-wrap: wrap;
    gap: 5px;
  }
  .clamp {
    display: -webkit-box;
    -webkit-line-clamp: 3;
    line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }
  .path {
    word-break: break-all;
  }
</style>
