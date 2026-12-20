<script lang="ts">
  // Log records, a row each: local time, stage, message (warnings and errors marked), data as JSON on request.
  // Each run starts under its own header. The parent supplies the scrolling box.
  import type { LogRecord } from "../lib/api";
  import { stageLabel } from "../lib/format";

  let { records, empty }: { records: LogRecord[]; empty: string } = $props();

  const time = (at: number) => new Date(at * 1000).toLocaleTimeString();
  const date = (at: number) => new Date(at * 1000).toLocaleString();
</script>

<div class="records mono">
  {#each records as r}
    {#if r.kind === "start" && !r.stage}
      <div class="run">{date(r.at)} · {r.message}</div>
    {:else}
      <div class="record {r.kind}">
        <span class="faint">{time(r.at)}</span>
        <span class="stage">{r.stage ? stageLabel(r.stage) : ""}</span>
        <!-- One line: the message keeps its own line breaks (pre-wrap), so markup whitespace would show. -->
        <span class="message">{#if r.kind === "warning"}<b>Warning:</b> {:else if r.kind === "error"}<b>Error:</b> {/if}{r.message}{#if r.data != null}<details><summary>JSON</summary><pre>{JSON.stringify(r.data, null, 2)}</pre></details>{/if}</span>
      </div>
    {/if}
  {:else}
    <div class="empty faint">{empty}</div>
  {/each}
</div>

<style>
  .records {
    display: grid;
    grid-template-columns: max-content max-content 1fr;
    column-gap: 12px;
    row-gap: 1px;
    font-size: 11.5px;
  }
  .record {
    display: contents;
  }
  .run {
    grid-column: 1 / -1;
    margin-top: 8px;
    padding-bottom: 2px;
    border-bottom: 1px solid var(--border);
    color: var(--text);
  }
  .run:first-child {
    margin-top: 0;
  }
  .empty {
    grid-column: 1 / -1;
  }
  .stage {
    color: var(--muted);
  }
  .message {
    white-space: pre-wrap;
    word-break: break-word;
  }
  .start .message,
  .done .message {
    color: var(--faint);
  }
  .note .message {
    color: var(--text);
  }
  .warning .message {
    color: var(--warn);
  }
  .error .message {
    color: var(--danger);
  }
  details {
    margin: 2px 0 4px;
  }
  summary {
    cursor: pointer;
    color: var(--accent);
  }
  pre {
    margin: 4px 0 0;
    white-space: pre-wrap;
  }
</style>
