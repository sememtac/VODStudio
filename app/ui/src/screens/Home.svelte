<script lang="ts">
  import { getCurrentWebview } from "@tauri-apps/api/webview";
  import { open } from "@tauri-apps/plugin-dialog";
  import { onMount } from "svelte";
  import { api, type ProbeInfo, type RunOutcome } from "../lib/api";
  import { basename, errorText, extension, stem } from "../lib/format";
  import { recentRuns } from "../lib/settings";

  let { onloaded, onresults }: { onloaded: (p: ProbeInfo) => void; onresults: (o: RunOutcome) => void } = $props();

  const VIDEO = ["mp4", "mkv", "mov", "m4v", "webm", "flv", "ts", "avi"];
  let hovering = $state(false);
  let busy = $state("");
  let error = $state("");
  const recent = recentRuns();

  async function load(path: string) {
    error = "";
    busy = `Reading ${basename(path)}…`;
    try {
      onloaded(await api.probe(path));
    } catch (e) {
      error = errorText(e);
    } finally {
      busy = "";
    }
  }

  async function choose() {
    const file = await open({
      multiple: false,
      directory: false,
      title: "Choose a VOD",
      filters: [{ name: "Video", extensions: VIDEO }],
    });
    if (typeof file === "string") load(file);
  }

  /** Opens saved results: a job file (`.vodstudio`), or an older run's `run.json` or output folder. */
  async function openResults(path?: string) {
    error = "";
    const file =
      path ??
      (await open({
        multiple: false,
        directory: false,
        title: "Open saved results",
        filters: [
          { name: "VODStudio job", extensions: ["vodstudio"] },
          { name: "Older results (run.json)", extensions: ["json"] },
        ],
      }));
    if (typeof file !== "string") return;
    try {
      onresults(await api.loadResults(file));
    } catch (e) {
      error = `Couldn't open saved results (${errorText(e)})`;
    }
  }

  onMount(() => {
    let stop: (() => void) | undefined;
    getCurrentWebview()
      .onDragDropEvent((event) => {
        const p = event.payload;
        if (p.type === "enter" || p.type === "over") hovering = true;
        else if (p.type === "drop") {
          hovering = false;
          // A job file opens its results; a video is set up for a run.
          const job = p.paths.find((x) => extension(x) === "vodstudio");
          const path = p.paths.find((x) => VIDEO.includes(extension(x))) ?? p.paths[0];
          if (job) openResults(job);
          else if (path) load(path);
        } else hovering = false;
      })
      .then((unlisten) => (stop = unlisten));
    return () => stop?.();
  });
</script>

<div class="home">
  <div class="intro">
    <h1>Find a VOD's best moments</h1>
    <p class="muted">
      Drop in a video: a stream recording, a podcast, anything with talking in it. VODStudio transcribes it, has a
      language model pick moments you're after, and writes timelines for DaVinci Resolve or Premiere, plus a list of
      every moment.
    </p>
  </div>

  <button class="drop" class:hovering onclick={choose} disabled={!!busy}>
    {#if busy}
      <span class="big">⏳</span>
      <span>{busy}</span>
    {:else}
      <span class="big">⬇</span>
      <span class="strong">Drop a VOD here, or click to choose one</span>
      <span class="faint">MP4, MKV, MOV, FLV, WebM… anything ffmpeg reads. Big files are fine: nothing is copied. Drop a .vodstudio job file to open its results.</span>
    {/if}
  </button>

  {#if error}<div class="notice danger">{error}</div>{/if}

  <div class="lower">
    <div class="recent">
      <div class="row between">
        <h2>Recent</h2>
        <button class="ghost small" onclick={() => openResults()}>Open saved results…</button>
      </div>
      {#if recent.length === 0}
        <p class="faint">Finished runs show up here. Each is saved as a job file next to its VOD, so it reopens without running again.</p>
      {:else}
        <ul>
          {#each recent as r}
            <li>
              <button class="item" onclick={() => openResults(r.path ?? r.outputDir)}>
                <span class="strong">{basename(r.outputDir) || stem(r.vod)}</span>
                <span class="faint">{r.moments} moments · {new Date(r.when).toLocaleString()}</span>
              </button>
              <button class="ghost small" onclick={() => load(r.vod)}>Set up again</button>
            </li>
          {/each}
        </ul>
      {/if}
    </div>
    <div class="how">
      <h2>What you get</h2>
      <ol class="muted">
        <li><b>A job file</b> (.vodstudio): settings, moments and log of every run, to open here any time.</li>
        <li><b>Edit/</b> a montage of highlights, as long as you choose, and a selects timeline with every moment (FCP7 XML). Cuts point at your original VOD, so each can be extended.</li>
        <li><b>Analysis/</b> moment lists (Markdown, CSV, JSON) and transcript files, in formats you pick.</li>
        <li><b>Work/</b> audio, transcript and model answers, reused when you run it again. Safe to delete.</li>
      </ol>
      <p class="faint">All of it goes in a folder named after your VOD, next to it unless you pick another place.</p>
    </div>
  </div>
</div>

<style>
  .home {
    max-width: 980px;
    margin: 20px auto;
    display: flex;
    flex-direction: column;
    gap: 22px;
  }
  .intro {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .drop {
    height: 230px;
    border: 2px dashed #3a3452;
    border-radius: 18px;
    background: var(--panel);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 10px;
    font-size: 15px;
  }
  .drop:hover:not(:disabled),
  .drop.hovering {
    border-color: var(--accent);
    background: #1d1a2a;
  }
  .big {
    font-size: 34px;
  }
  .strong {
    font-weight: 600;
  }
  .lower {
    display: grid;
    grid-template-columns: 1.2fr 1fr;
    gap: 18px;
  }
  .recent,
  .how {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .between {
    justify-content: space-between;
  }
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  li {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .item {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 2px;
    text-align: left;
    background: var(--panel-2);
  }
  ol {
    margin: 0;
    padding-left: 18px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  b {
    color: var(--text);
    font-weight: 600;
  }
</style>
