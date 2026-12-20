<script lang="ts">
  import { onDestroy, onMount } from "svelte";
  import { api, type JobEvent, type MediaInfo, type RunOutcome, type RunRequest, type Stage } from "../lib/api";
  import { basename, clock, errorText } from "../lib/format";

  let {
    request,
    media,
    onfinished,
    onback,
  }: { request: RunRequest; media: MediaInfo; onfinished: (o: RunOutcome) => void; onback: () => void } = $props();

  type State = "pending" | "running" | "done" | "skipped";
  interface Row {
    stage: Stage;
    label: string;
    state: State;
    fraction: number;
    detail: string;
    started: number;
    seconds: number;
  }

  const labels: [Stage, string][] = [
    ["probe", "Read the video"],
    ["download", "Download the speech model"],
    ["extract_audio", "Extract the audio"],
    ["transcribe", "Transcribe"],
    ["signals", "Measure loudness"],
    ["select", "Find moments"],
    ["export", "Write timelines and lists"],
  ];

  let rows = $state<Row[]>([]);
  let notes = $state<string[]>([]);
  let status = $state<"running" | "stopping" | "stopped" | "failed">("running");
  let error = $state("");
  let elapsed = $state(0);
  let startedAt = 0;
  let timer: ReturnType<typeof setInterval> | undefined;

  function reset() {
    rows = labels.map(([stage, label]) => ({ stage, label, state: "pending", fraction: 0, detail: "", started: 0, seconds: 0 }));
    notes = [];
    error = "";
    status = "running";
    startedAt = Date.now();
    elapsed = 0;
  }

  function row(stage: Stage) {
    return rows.find((r) => r.stage === stage);
  }

  function onEvent(e: JobEvent) {
    switch (e.event) {
      case "stage_started": {
        const r = row(e.stage);
        if (r) Object.assign(r, { state: "running", started: Date.now(), fraction: 0, detail: "" });
        break;
      }
      case "progress": {
        const r = row(e.stage);
        if (r) Object.assign(r, { state: "running", fraction: e.fraction, detail: e.detail ?? r.detail });
        break;
      }
      case "stage_finished": {
        const r = row(e.stage);
        if (r) Object.assign(r, { state: "done", fraction: 1, seconds: (Date.now() - r.started) / 1000 });
        break;
      }
      case "note":
        notes = [...notes, e.message];
        break;
      case "failed":
        notes = [...notes, `${e.stage}: ${e.message}`];
        break;
      case "done":
        for (const r of rows) if (r.state === "pending") r.state = "skipped";
        break;
    }
  }

  async function go() {
    reset();
    clearInterval(timer);
    timer = setInterval(() => (elapsed = (Date.now() - startedAt) / 1000), 1000);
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
      }
    }
  }

  async function stop() {
    status = "stopping";
    await api.cancelRun();
  }

  onMount(go);
  onDestroy(() => clearInterval(timer));

  const current = $derived(rows.find((r) => r.state === "running"));
</script>

<div class="run">
  <div class="head">
    <div>
      <h1>{status === "stopped" ? "Stopped" : status === "failed" ? "Something went wrong" : "Working on it"}</h1>
      <p class="muted">{basename(media.path)} · {clock(media.duration_s)} · {request.model.model}</p>
    </div>
    <div class="right">
      <span class="elapsed mono">{clock(elapsed)}</span>
      {#if status === "running"}
        <button class="danger" onclick={stop}>Stop</button>
      {:else if status === "stopping"}
        <button disabled>Stopping…</button>
      {/if}
    </div>
  </div>

  <div class="stages">
    {#each rows as r}
      <div class="stage" class:running={r.state === "running"} class:done={r.state === "done"} class:skipped={r.state === "skipped"}>
        <span class="icon">
          {#if r.state === "done"}✓{:else if r.state === "running"}<span class="spin">◐</span>{:else if r.state === "skipped"}–{:else}·{/if}
        </span>
        <div class="what">
          <div class="row between">
            <span class="label">{r.label}</span>
            <span class="faint small">
              {#if r.state === "done"}{r.seconds < 1 ? "<1 s" : clock(r.seconds)}{:else if r.state === "skipped"}not needed{:else if r.state === "running"}{Math.round(r.fraction * 100)}%{/if}
            </span>
          </div>
          {#if r.state === "running"}
            <div class="bar"><div style={`width: ${Math.max(2, r.fraction * 100)}%`}></div></div>
            {#if r.detail}<span class="faint small">{r.detail}</span>{/if}
          {/if}
        </div>
      </div>
    {/each}
  </div>

  {#if current?.stage === "select"}
    <p class="faint small">The model reads the transcript two minutes at a time. The first request also loads the model, which can take a minute.</p>
  {/if}

  {#if notes.length}
    <div class="notes">
      {#each notes as n}<p class="small">{n}</p>{/each}
    </div>
  {/if}

  {#if status === "stopped" || status === "failed"}
    <div class="notice {status === 'failed' ? 'danger' : 'warn'}">
      {#if status === "failed"}<p class="mono">{error}</p>{/if}
      <p class="muted">Finished steps are saved in the output folder's Work/ folder; running again picks up where this stopped.</p>
      <div class="row">
        <button class="primary" onclick={go}>{status === "stopped" ? "Resume" : "Try again"}</button>
        <button onclick={onback}>Back to setup</button>
      </div>
    </div>
  {/if}
</div>

<style>
  .run {
    max-width: 820px;
    margin: 10px auto;
    display: flex;
    flex-direction: column;
    gap: 18px;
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
    gap: 14px;
  }
  .elapsed {
    font-size: 18px;
    color: var(--muted);
  }
  .stages {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 6px 0;
  }
  .stage {
    display: flex;
    gap: 14px;
    padding: 12px 18px;
    border-bottom: 1px solid #262236;
    color: var(--faint);
  }
  .stage:last-child {
    border-bottom: none;
  }
  .stage.running,
  .stage.done {
    color: var(--text);
  }
  .stage.running {
    background: #1e1a2c;
  }
  .stage.skipped {
    color: var(--faint);
  }
  .icon {
    width: 20px;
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
  .what {
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .between {
    justify-content: space-between;
  }
  .label {
    font-weight: 500;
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
</style>
