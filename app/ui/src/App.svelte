<script lang="ts">
  import { onMount } from "svelte";
  import MemoryMonitor from "./components/MemoryMonitor.svelte";
  import { api, type AppInfo, type ProbeInfo, type RunOutcome, type RunRequest } from "./lib/api";
  import { errorText } from "./lib/format";
  import { memory } from "./lib/memory.svelte";
  import { known } from "./lib/providers.svelte";
  import { draftOf, loadDraft, oldModelsDir, rememberRun, saveDraft, type Draft } from "./lib/draft";
  import { loadSettings, migrateSettings, readKeys, setupOf } from "./lib/settings.svelte";
  import Home from "./screens/Home.svelte";
  import Results from "./screens/Results.svelte";
  import Run from "./screens/Run.svelte";
  import SettingsScreen from "./screens/Settings.svelte";
  import Setup from "./screens/Setup.svelte";

  type Screen = "home" | "setup" | "run" | "results" | "settings";

  let app = $state<AppInfo | null>(null);
  /** The run being set up: a profile as edited, and where results go. */
  let draft = $state<Draft | null>(null);
  let failure = $state("");
  let screen = $state<Screen>("home");
  /** Where Settings goes back to. */
  let back = $state<Screen>("home");
  let vod = $state<ProbeInfo | null>(null);
  let request = $state<RunRequest | null>(null);
  let outcome = $state<RunOutcome | null>(null);

  onMount(async () => {
    try {
      app = await api.appInfo();
      known.list = app.providers;
      const modelsDir = oldModelsDir();
      const loaded = loadDraft((await api.profiles()).profiles);
      await loadSettings();
      // Once, and not needed to start.
      await migrateSettings(loaded.profile, modelsDir).catch(() => {});
      await readKeys().catch(() => {});
      draft = loaded;
    } catch (e) {
      failure = errorText(e);
    }
  });

  // Remember every change (deep: the stringify reads every field).
  $effect(() => {
    if (draft) saveDraft(JSON.parse(JSON.stringify(draft)));
  });

  // The memory monitor lists the models loaded where the chosen model runs.
  $effect(() => {
    if (!draft) return;
    memory.provider = draft.profile.model.provider;
    // Where a model set up in Settings runs; for one that isn't, the profile's address.
    const s = setupOf(draft.profile.model);
    memory.baseUrl = (s ? s.base_url : draft.profile.base_url)?.trim() || null;
  });

  // Only a run being set up or running has memory needs to show.
  $effect(() => {
    if (screen === "home" || screen === "results") memory.plan = [];
  });

  function openSettings() {
    if (screen !== "settings") back = screen;
    screen = "settings";
  }

  function finished(result: RunOutcome) {
    outcome = result;
    rememberRun({
      vod: result.summary.vod,
      outputDir: result.summary.output_dir,
      path: result.job_file ?? result.summary.output_dir,
      moments: result.summary.moments,
      when: Date.now(),
    });
    screen = "results";
  }

  /** Runs a finished run's request again (its finished steps are reused). */
  function runAgain(r: RunRequest) {
    if (!outcome) return;
    const s = outcome.summary;
    vod = { media: s.media, playable: outcome.playable, output_dir: s.output_dir };
    request = r;
    screen = "run";
  }

  /** Opens a run's settings in Setup as they were (results from before job files have none: the VOD only). */
  async function setUpAgain(path: string, from: RunRequest | null) {
    try {
      vod = await api.probe(path);
      if (from) draft = draftOf(from);
      screen = "setup";
    } catch (e) {
      failure = errorText(e);
    }
  }

  const steps: { id: Screen; label: string }[] = [
    { id: "home", label: "VOD" },
    { id: "setup", label: "Set up" },
    { id: "run", label: "Run" },
    { id: "results", label: "Results" },
  ];
  const order = (s: Screen) => steps.findIndex((x) => x.id === s);
  /** The step shown: Settings is no step of its own. */
  const step = $derived(screen === "settings" ? back : screen);

  /** The last run of the VOD being set up (or the results on screen): its name, segment and transcript file. */
  const lastRequest = $derived(
    vod ? ([request, outcome?.summary.request].find((r) => r?.vod === vod!.media.path) ?? null) : null,
  );
</script>

<div class="shell">
  <header class="top">
    <div class="brand">
      <span class="logo">▶</span>
      <span class="name">VODStudio</span>
      {#if app}<span class="faint version">v{app.version}</span>{/if}
    </div>
    <nav class="steps">
      {#each steps as s, i}
        <span class="stepper" class:current={step === s.id} class:done={order(step) > i}>
          <span class="dot">{order(step) > i ? "✓" : i + 1}</span>{s.label}
        </span>
        {#if i < steps.length - 1}<span class="line"></span>{/if}
      {/each}
    </nav>
    <div class="actions">
      {#if screen !== "home" && screen !== "run"}
        <button class="ghost" onclick={() => (screen = "home")}>New VOD</button>
      {/if}
      {#if screen !== "run" && screen !== "settings"}
        <button class="ghost" onclick={openSettings} title="Language models, speech models, GPU">Settings</button>
      {/if}
    </div>
  </header>

  <main>
    {#if failure}
      <div class="notice danger">{failure}</div>
    {/if}
    {#if !app || !draft}
      {#if !failure}<p class="muted loading">Starting…</p>{/if}
    {:else}
      {#if screen === "settings"}
        <SettingsScreen {app} onback={() => (screen = back)} />
      {/if}
      <!-- Settings opens over the screen it came from, which keeps what's on it (a segment, a job name). -->
      <div hidden={screen === "settings"}>
        {#if step === "home"}
          <Home
            onloaded={(p) => {
              vod = p;
              screen = "setup";
            }}
            onresults={finished}
          />
        {:else if step === "setup" && vod}
          <Setup
            {app}
            {vod}
            segment={lastRequest?.segment ?? null}
            transcript={lastRequest?.transcript ?? null}
            jobName={lastRequest?.job_name ?? null}
            bind:draft
            onstart={(r) => {
              request = r;
              screen = "run";
            }}
            onsettings={openSettings}
            onopenprevious={async (dir) => {
              try {
                finished(await api.loadResults(dir));
              } catch (e) {
                failure = errorText(e);
              }
            }}
          />
        {:else if step === "run" && request && vod}
          <Run {request} media={vod.media} onfinished={finished} onback={() => (screen = "setup")} />
        {:else if step === "results" && outcome}
          <Results
            {outcome}
            onsetup={() => setUpAgain(outcome!.summary.vod, outcome!.summary.request ?? null)}
            onrerun={runAgain}
          />
        {/if}
      </div>
    {/if}
  </main>

  <footer class="status">
    {#if app}<MemoryMonitor />{/if}
  </footer>
</div>

<style>
  .shell {
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }
  .top {
    position: sticky;
    top: 0;
    z-index: 10;
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: center;
    padding: 12px 22px;
    background: rgba(17, 16, 23, 0.92);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 9px;
  }
  .logo {
    width: 26px;
    height: 26px;
    border-radius: 7px;
    display: grid;
    place-items: center;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    color: #fff;
    font-size: 12px;
  }
  .name {
    font-weight: 700;
    letter-spacing: 0.02em;
  }
  .version {
    font-size: 12px;
  }
  .steps {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .stepper {
    display: flex;
    align-items: center;
    gap: 7px;
    color: var(--faint);
    font-size: 13px;
  }
  .stepper .dot {
    width: 20px;
    height: 20px;
    border-radius: 50%;
    display: grid;
    place-items: center;
    font-size: 11px;
    background: var(--panel-3);
  }
  .stepper.current {
    color: var(--text);
  }
  .stepper.current .dot {
    background: var(--accent);
    color: #fff;
  }
  .stepper.done {
    color: var(--muted);
  }
  .stepper.done .dot {
    background: #18392b;
    color: var(--ok);
  }
  .line {
    width: 28px;
    height: 1px;
    background: var(--border);
  }
  .actions {
    display: flex;
    justify-content: flex-end;
    align-items: center;
    gap: 10px;
  }
  .status {
    position: sticky;
    bottom: 0;
    z-index: 10;
    background: rgba(17, 16, 23, 0.96);
    backdrop-filter: blur(8px);
    border-top: 1px solid var(--border);
  }
  main {
    flex: 1;
    padding: 22px;
    max-width: 1400px;
    width: 100%;
    margin: 0 auto;
  }
  .loading {
    padding: 40px;
    text-align: center;
  }
</style>
