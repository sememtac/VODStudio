<script lang="ts">
  import { open } from "@tauri-apps/plugin-dialog";
  import { untrack } from "svelte";
  import CriteriaEditor from "../components/CriteriaEditor.svelte";
  import ItemList from "../components/ItemList.svelte";
  import ProfileBar from "../components/ProfileBar.svelte";
  import Section from "../components/Section.svelte";
  import SegmentPicker from "../components/SegmentPicker.svelte";
  import {
    api,
    mediaUrl,
    type AppInfo,
    type Fit,
    type KeySource,
    type ModelInfo,
    type ProbeInfo,
    type Resources,
    type RunRequest,
    type RunSummary,
    type Span,
    type SpeechModel,
  } from "../lib/api";
  import { basename, clock, errorText, parseClock, relative, size, stem } from "../lib/format";
  import { memory, planRun, pollMemory } from "../lib/memory.svelte";
  import {
    hasOutput,
    minutes,
    namesFrom,
    outputs,
    setOutput,
    type Draft,
    type Montage,
    type Provider,
    type Selects,
  } from "../lib/settings";

  let {
    app,
    vod,
    draft = $bindable(),
    segment: initial = null,
    transcript: initialTranscript = null,
    jobName: initialName = null,
    onstart,
    onopenprevious,
  }: {
    app: AppInfo;
    vod: ProbeInfo;
    draft: Draft;
    /** The part of this VOD a run was last set up for. */
    segment?: Span | null;
    /** The transcript file the last run of this VOD used. */
    transcript?: string | null;
    /** The name the last run of this VOD was given. */
    jobName?: string | null;
    onstart: (r: RunRequest) => void;
    onopenprevious: (dir: string) => void;
  } = $props();

  const media = $derived(vod.media);

  // The part of the VOD to process: it belongs to this VOD, so it's not a saved setting.
  let segStart = $state(untrack(() => initial?.start ?? 0));
  let segEnd = $state(untrack(() => initial?.end ?? vod.media.duration_s));
  let video = $state<HTMLVideoElement | null>(null);
  const segment = $derived<Span | null>(
    segStart <= 0.05 && segEnd >= media.duration_s - 0.05 ? null : { start: segStart, end: segEnd },
  );
  const segLength = $derived(segment ? segment.end - segment.start : media.duration_s);

  // Where the transcript comes from: it belongs to this VOD, so it isn't part of the profile.
  let transcriptSource = $state<"whisper" | "file">(untrack(() => (initialTranscript || !app.whisper ? "file" : "whisper")));
  let transcriptPath = $state(untrack(() => initialTranscript ?? ""));

  // The profile's montage and selects, when it writes them, and its window judge's settings.
  const montage = $derived(draft.profile.outputs.find((o): o is Montage => o.tier === "montage"));
  const selects = $derived(draft.profile.outputs.find((o): o is Selects => o.tier === "selects"));
  const bumperPath = $derived(montage?.bumper.source.kind === "file" ? montage.bumper.source.path : "");
  const judge = $derived(draft.profile.strategy.kind === "window_judge" ? draft.profile.strategy : null);
  const listFormats = [["markdown", "Markdown"], ["csv", "CSV"], ["json", "JSON"]] as const;
  const transcriptFormats = [["srt", "SRT"], ["vtt", "VTT"], ["txt", "Text"], ["json", "JSON"]] as const;

  function setBumper(path: string | null) {
    if (montage) montage.bumper.source = path ? { kind: "file", path } : { kind: "none" };
  }

  // Montage length as typed (m:ss): the profile gets it once it reads as a time.
  let montageText = $state("");
  $effect(() => {
    const airtime = montage?.target_s;
    if (airtime !== undefined && untrack(() => parseClock(montageText)) !== airtime) montageText = minutes(airtime);
  });
  function setMontageLength(text: string) {
    montageText = text;
    const s = parseClock(text);
    if (montage && s !== null && s > 0) montage.target_s = s;
  }

  const providers: { id: Provider; label: string; url: string }[] = [
    { id: "ollama", label: "Ollama (local)", url: "http://127.0.0.1:11434 (default)" },
    { id: "lmstudio", label: "LM Studio (local)", url: "http://127.0.0.1:1234/v1 (default)" },
    { id: "llamacpp", label: "llama.cpp server (local)", url: "http://127.0.0.1:8080/v1 (default)" },
    { id: "anthropic", label: "Claude (Anthropic API)", url: "https://api.anthropic.com (default)" },
    { id: "openai", label: "OpenAI API", url: "https://api.openai.com/v1 (default)" },
    { id: "gemini", label: "Gemini API", url: "https://generativelanguage.googleapis.com/v1beta/openai (default)" },
    { id: "custom", label: "Other server (OpenAI-compatible)", url: "http://host:port/v1 (required)" },
  ];
  /** The APIs: their keys live in the OS keychain. */
  const keyed: Provider[] = ["anthropic", "openai", "gemini"];
  const envNames: Partial<Record<Provider, string>> = {
    anthropic: "ANTHROPIC_API_KEY",
    openai: "OPENAI_API_KEY",
    gemini: "GEMINI_API_KEY",
  };
  const languages: [string, string][] = [
    ["", "Detect automatically"],
    ["en", "English"],
    ["es", "Spanish"],
    ["pt", "Portuguese"],
    ["fr", "French"],
    ["de", "German"],
    ["it", "Italian"],
    ["nl", "Dutch"],
    ["pl", "Polish"],
    ["sv", "Swedish"],
    ["tr", "Turkish"],
    ["ru", "Russian"],
    ["uk", "Ukrainian"],
    ["ar", "Arabic"],
    ["hi", "Hindi"],
    ["ja", "Japanese"],
    ["ko", "Korean"],
    ["zh", "Chinese"],
  ];
  const speechNotes: Record<string, string> = {
    tiny: "fastest, rough",
    base: "fast, rough",
    small: "good on a CPU",
    "small-q5_1": "small, smaller download",
    "medium-q5_0": "better, slower on a CPU",
    "large-v3-turbo": "best; use with a GPU",
    "large-v3-turbo-q5_0": "best, smaller download",
    "large-v3-turbo-q8_0": "best, medium download",
  };

  // Model: the connection check lists what the provider has; its result stays on screen with the time it ran.
  type Check =
    | { state: "idle" }
    | { state: "checking" }
    | { state: "ok"; at: Date }
    | { state: "failed"; at: Date; error: string };
  let models = $state<ModelInfo[]>([]);
  let check = $state<Check>({ state: "idle" });
  let checking = $state(false);
  let checkedFor = $state("");
  const provider = $derived(providers.find((p) => p.id === draft.profile.model.provider) ?? providers[0]);
  const runtime = $derived(provider.label.replace(/ \(.*\)$/, ""));
  const baseUrl = $derived(draft.profile.base_url?.trim() || null);
  const address = $derived(baseUrl ?? provider.url.replace(/ \(.*\)$/, ""));
  const time = (d: Date) => d.toLocaleTimeString();
  /** Waits until `ms` after `since`: a check that answers at once still shows that it ran. */
  const atLeast = (since: number, ms: number) =>
    new Promise((done) => setTimeout(done, Math.max(0, since + ms - Date.now())));

  async function checkModels() {
    checking = true;
    check = { state: "checking" };
    const key = `${draft.profile.model.provider}|${baseUrl}`;
    const started = Date.now();
    try {
      const list = await api.listModels(draft.profile.model.provider, baseUrl);
      await atLeast(started, 600);
      models = list;
      if (models.length && !models.some((m) => m.id === draft.profile.model.model))
        draft.profile.model.model = models[0].id;
      check = { state: "ok", at: new Date() };
    } catch (e) {
      await atLeast(started, 600);
      models = [];
      check = { state: "failed", at: new Date(), error: errorText(e) };
    } finally {
      // Checked for these settings, even when it failed: the button checks again (no retry loop).
      checkedFor = key;
      checking = false;
    }
  }

  // Test model: one small question that needs a structured answer, as a run asks; it loads the model.
  type Test =
    | { state: "testing"; key: string }
    | { state: "ok"; key: string; seconds: number; at: Date }
    | { state: "failed"; key: string; error: string; at: Date };
  let test = $state<Test | null>(null);
  const testKey = $derived(`${draft.profile.model.provider}|${baseUrl}|${draft.profile.model.model}`);
  const shownTest = $derived(test?.key === testKey ? test : null);

  async function testModel() {
    const key = testKey;
    test = { state: "testing", key };
    try {
      const r = await api.testModel(draft.profile.model.provider, baseUrl, draft.profile.model.model);
      test = { state: "ok", key, seconds: r.seconds, at: new Date() };
    } catch (e) {
      test = { state: "failed", key, error: errorText(e), at: new Date() };
    }
    pollMemory();
  }

  $effect(() => {
    // Check once on arrival and again whenever the provider or its address changes; an API without a key
    // saved has nothing to check yet.
    const key = `${draft.profile.model.provider}|${baseUrl}`;
    if (needsKey && keySource !== "keychain" && keySource !== "environment") return;
    if (key !== checkedFor && !checking) {
      const timer = setTimeout(checkModels, 300);
      return () => clearTimeout(timer);
    }
  });

  // API key: typed here once, then kept only in the OS keychain.
  const needsKey = $derived(keyed.includes(draft.profile.model.provider as Provider));
  /** undefined: not known yet; null: no key. */
  let keySource = $state<KeySource | null | undefined>(undefined);
  let keyText = $state("");
  let keyError = $state("");
  $effect(() => {
    const p = draft.profile.model.provider;
    if (!keyed.includes(p as Provider)) return;
    keySource = undefined;
    api.apiKeySource(p).then((s) => (keySource = s)).catch((e) => (keyError = errorText(e)));
  });

  async function saveKey() {
    keyError = "";
    try {
      await api.setApiKey(draft.profile.model.provider, keyText);
      keyText = "";
      keySource = await api.apiKeySource(draft.profile.model.provider);
      checkModels();
    } catch (e) {
      keyError = errorText(e);
    }
  }

  async function deleteKey() {
    keyError = "";
    try {
      await api.deleteApiKey(draft.profile.model.provider);
      keySource = await api.apiKeySource(draft.profile.model.provider);
    } catch (e) {
      keyError = errorText(e);
    }
  }

  const selectedModel = $derived(models.find((m) => m.id === draft.profile.model.model) ?? null);
  let fit = $state<Fit | null>(null);
  let resources = $state<Resources | null>(null);
  $effect(() => {
    const bytes = selectedModel?.size_bytes ?? null;
    api.resources(bytes).then((r) => {
      resources = r.resources;
      fit = r.fit;
    });
  });
  const freeVram = $derived(
    resources?.gpus.reduce((best, g) => Math.max(best, g.total_mb - g.used_mb), 0) ?? 0,
  );

  // Speech models: which are already downloaded.
  let speech = $state<SpeechModel[]>([]);
  $effect(() => {
    const dir = draft.modelsDir || null;
    api.speechModels(dir).then((s) => (speech = s));
  });
  const speechModel = $derived(speech.find((s) => s.id === draft.profile.speech.model));

  /** The job's name, which its output folder, job file and timelines take; "" = the VOD's. */
  let jobName = $state(untrack(() => initialName ?? ""));
  let outputDir = $state("");
  /** Results an earlier run left in that folder. */
  let previous = $state<RunSummary | null>(null);
  // A transcript an earlier run left in Work/: the engine reuses it instead of transcribing.
  let reused = $state<string | null>(null);
  $effect(() => {
    const name = jobName.trim() || null;
    const base = draft.outputBase || null;
    const part = segment ? { start: segment.start, end: segment.end } : null;
    const speech = { ...$state.snapshot(draft.profile.speech), vocabulary: [] };
    // Not on every step of a drag, or every key.
    const timer = setTimeout(() => {
      api.outputDir(media.path, name, base, part).then(async (d) => {
        outputDir = d;
        previous = await api.previousResults(d);
      });
      api.reusedTranscript(media.path, name, base, part, speech).then((t) => (reused = t));
    }, 200);
    return () => clearTimeout(timer);
  });
  /** The output folder's name, which the job file and timelines take. */
  const folder = $derived(basename(outputDir) || stem(media.path));
  /** A reused transcript that isn't this folder's own: the one in the VOD's own folder (cut to the segment). */
  const reusedWhole = $derived(!!reused && !!outputDir && !reused.toLowerCase().startsWith(outputDir.toLowerCase()));

  // What this run will need, for the memory monitor.
  $effect(() => {
    const transcribing = transcriptSource === "whisper" && !reused;
    memory.plan = planRun({
      durationS: segLength,
      speech: transcribing && speechModel
        ? { id: speechModel.id, bytes: speechModel.size, gpu: app.gpu && draft.profile.speech.use_gpu }
        : null,
      llm: selectedModel?.size_bytes ? { id: selectedModel.id, bytes: selectedModel.size_bytes } : null,
      freeVramMb: freeVram,
    });
    memory.done = [];
  });

  /** What Start sends: this VOD (or part of it), where its results go, and the profile as edited. */
  const request = $derived<RunRequest>({
    vod: media.path,
    job_name: jobName.trim() || null,
    segment,
    output_base: draft.outputBase || null,
    transcript: transcriptSource === "file" ? transcriptPath : null,
    models_dir: draft.modelsDir || null,
    ...$state.snapshot(draft.profile),
  });

  // What keeps it from starting, as the engine checks it (the newest answer wins; Start checks again).
  let problems = $state<string[]>([]);
  let asked = 0;
  async function checkRequest(r: RunRequest) {
    const n = ++asked;
    const found = await api.validate(r);
    if (n === asked) problems = found;
    return found;
  }
  $effect(() => {
    const r = request;
    const timer = setTimeout(() => checkRequest(r), 150);
    return () => clearTimeout(timer);
  });
  const montageBad = $derived(!!montage && parseClock(montageText) === null);
  const issues = $derived([...problems, ...(montageBad ? ["Montage length isn't a time (m:ss)."] : [])]);
  let confirmBig = $state(false);

  async function start() {
    if ((await checkRequest(request)).length || montageBad) return;
    if (fit?.fit === "too_big" && !confirmBig) {
      confirmBig = true;
      return;
    }
    onstart(request);
  }

  async function pickFile(title: string, name: string, extensions: string[]) {
    const f = await open({ multiple: false, directory: false, title, filters: [{ name, extensions }] });
    return typeof f === "string" ? f : null;
  }

  async function pickFolder(title: string) {
    const d = await open({ multiple: false, directory: true, title });
    return typeof d === "string" ? d : null;
  }

  function addNames() {
    const have = draft.profile.speech.vocabulary.map((w) => w.trim()).filter(Boolean);
    draft.profile.speech.vocabulary = [...new Set([...have, ...namesFrom(draft.profile.criteria.context)])];
  }

  /** Category names: highlights, or those for review. */
  const labels = (highlight: boolean) =>
    draft.profile.criteria.categories
      .filter((c) => c.highlight === highlight)
      .map((c) => c.label.trim())
      .filter(Boolean)
      .join(", ");

  // Hints that follow the settings rather than fixed numbers.
  const span = (s: number) => (s % 60 === 0 ? `${s / 60} min` : `${s} s`);
  const picks = $derived(
    !judge || judge.picks_per_window === 1 ? "best moment" : `best ${judge.picks_per_window} moments`,
  );

  const fps = $derived(
    media.video ? Math.round((media.video.frame_rate.num / media.video.frame_rate.den) * 100) / 100 : 0,
  );
</script>

<div class="setup">
  <div class="main">
    <ProfileBar bind:draft folder={app.profiles_dir} />
    <Section
      step="1"
      title="Part of VOD"
      hint="All of it, or drag the handles (or type times) to process only a part; a part gets its own output folder."
    >
      {#if vod.playable}
        <!-- svelte-ignore a11y_media_has_caption -->
        <video bind:this={video} class="player" src={mediaUrl(media.path)} preload="metadata" controls></video>
      {:else}
        <p class="faint small">No preview for this format here (your editor plays it fine); times still work.</p>
      {/if}
      <SegmentPicker duration={media.duration_s} bind:start={segStart} bind:end={segEnd} {video} />
    </Section>

    <Section
      step="2"
      title="What to find"
      hint="Your categories (★ highlights) and what makes a moment worth cutting."
    >
      <CriteriaEditor bind:criteria={draft.profile.criteria} />
    </Section>

    <Section
      step="3"
      title="Language model"
      hint={judge
        ? `Reads transcript ${span(judge.window_s)} at a time, every ${span(judge.hop_s)}, and picks ${picks} in each.`
        : "Reads transcript in long chunks."}
    >
      <div class="grid2">
        <label class="field">
          <span>Runs on</span>
          <select bind:value={draft.profile.model.provider}>
            {#each providers as p}<option value={p.id}>{p.label}</option>{/each}
          </select>
        </label>
        <label class="field">
          <span>Address</span>
          <input
            type="text"
            bind:value={() => draft.profile.base_url ?? "", (v) => (draft.profile.base_url = v.trim() || null)}
            placeholder={provider.url}
          />
        </label>
      </div>
      {#if needsKey}
        <div class="field">
          <span>API key <span class="faint">· kept in OS keychain, never in profiles, job files or logs</span></span>
          <div class="row">
            <input
              type="password"
              bind:value={keyText}
              autocomplete="off"
              placeholder={keySource === "keychain"
                ? "saved (paste a new one to replace it)"
                : keySource === "environment"
                  ? `from ${envNames[draft.profile.model.provider as Provider]} (paste one to save it here)`
                  : "paste key"}
            />
            <button onclick={saveKey} disabled={!keyText.trim()}>Save key</button>
            {#if keySource === "keychain"}<button class="ghost" onclick={deleteKey}>Delete key</button>{/if}
          </div>
          {#if keyError}<span class="small danger-text">{keyError}</span>{/if}
        </div>
      {/if}
      <div class="row">
        <label class="field grow">
          <span>Model</span>
          {#if models.length}
            <select bind:value={draft.profile.model.model}>
              {#each models as m}<option value={m.id}>{m.id} {m.size_bytes ? `· ${size(m.size_bytes)}` : ""}</option>{/each}
            </select>
          {:else}
            <input type="text" bind:value={draft.profile.model.model} placeholder="model name, e.g. qwen3.5:9b" />
          {/if}
        </label>
        <div class="field">
          <span>&nbsp;</span>
          <div class="row">
            <button onclick={checkModels} disabled={checking}>{checking ? "Checking…" : "Check connection"}</button>
            <button
              onclick={testModel}
              disabled={!draft.profile.model.model || checking || shownTest?.state === "testing"}
              title="Asks this model one small question, as a run does (loads it into memory if it isn't)"
            >{shownTest?.state === "testing" ? "Testing…" : "Test model"}</button>
          </div>
        </div>
      </div>
      <div class="status {needsKey && keySource === null ? 'failed' : check.state}">
        {#if needsKey && keySource === null}
          <span class="mark">✗</span> No API key saved for {runtime}: paste one above.
        {:else if check.state === "checking"}
          <span class="spin">◐</span> Connecting to {runtime} at <span class="mono">{address}</span>…
        {:else if check.state === "ok"}
          <span class="mark">✓</span>
          Connected to {runtime} at <span class="mono">{address}</span> · {models.length} model{models.length === 1 ? "" : "s"}
          installed · checked {time(check.at)}
        {:else if check.state === "failed"}
          <span class="mark">✗</span> Can't reach {runtime} at <span class="mono">{address}</span> · checked {time(check.at)}
          <div class="faint">{check.error}</div>
          {#if draft.profile.model.provider === "ollama"}
            <div class="muted">Is Ollama running? Get it from ollama.com, then pull a model, e.g. <span class="mono">ollama pull qwen3.5:9b</span>.</div>
          {/if}
        {:else}
          Not checked yet.
        {/if}
        {#if check.state === "ok" && !models.length}
          <div class="warn-text">No models installed there yet: pull one first.</div>
        {/if}
      </div>
      {#if shownTest}
        <div class="status {shownTest.state === 'testing' ? 'checking' : shownTest.state}">
          {#if shownTest.state === "testing"}
            <span class="spin">◐</span> Asking {draft.profile.model.model} a test question (it loads into memory first: can take a minute)…
          {:else if shownTest.state === "ok"}
            <span class="mark">✓</span> {draft.profile.model.model} answered in {shownTest.seconds.toFixed(1)} s · {time(shownTest.at)} · ready for a run
          {:else}
            <span class="mark">✗</span> {draft.profile.model.model} didn't answer · {time(shownTest.at)}
            <div class="faint">{shownTest.error}</div>
          {/if}
        </div>
      {/if}
      {#if selectedModel && fit}
        <div class="row wrap">
          {#if fit.fit === "gpu"}
            <span class="chip ok">Fits on GPU</span>
          {:else if fit.fit === "split"}
            <span class="chip warn">About {(fit.ram_mb / 1024).toFixed(1)} GB runs from RAM: slower</span>
          {:else}
            <span class="chip danger">{(fit.short_mb / 1024).toFixed(1)} GB more than is free: would push other programs out of memory</span>
          {/if}
          {#if resources}
            <span class="faint small">
              {#if resources.gpus.length}GPU {(freeVram / 1024).toFixed(1)} GB free ·{/if}
              RAM {(resources.ram_available_mb / 1024).toFixed(1)} GB available
            </span>
          {/if}
        </div>
      {/if}
    </Section>

    <Section step="4" title="Transcript" hint="Moments are found in what's said: everything starts from a transcript.">
      <div class="choice">
        <label class="check">
          <input type="radio" value="whisper" bind:group={transcriptSource} disabled={!app.whisper} />
          Transcribe it here {app.whisper ? "" : "(not in this build)"}
        </label>
        <label class="check">
          <input type="radio" value="file" bind:group={transcriptSource} />
          Use an existing transcript
        </label>
      </div>

      {#if reused && transcriptSource === "whisper"}
        <div class="notice ok small">
          {#if reusedWhole}
            {segment
              ? "A transcript of the whole VOD from an earlier run is cut to this part"
              : "A transcript of this VOD from an earlier run is reused"}
            ({reused}), so speech settings below don't apply. Delete that file to transcribe again.
          {:else}
            This VOD already has a transcript from an earlier run ({relative(reused, outputDir)}): it's reused, so
            speech settings below don't apply. Delete that file to transcribe again.
          {/if}
          <button class="ghost small" onclick={() => api.openPath(reused!, true)}>Show it</button>
        </div>
      {/if}
      {#if transcriptSource === "whisper"}
        <div class="grid2">
          <label class="field">
            <span>Speech model</span>
            <select bind:value={draft.profile.speech.model}>
              {#each speech as s}
                <option value={s.id}>{s.id} · {size(s.size)} · {speechNotes[s.id] ?? ""}{s.installed ? " · downloaded" : ""}</option>
              {/each}
            </select>
          </label>
          <label class="field">
            <span>Language</span>
            <select
              bind:value={() => draft.profile.speech.language ?? "", (v) => (draft.profile.speech.language = v || null)}
            >
              {#each languages as [code, name]}<option value={code}>{name}</option>{/each}
            </select>
          </label>
        </div>
        {#if !draft.profile.speech.language}
          <p class="faint small">
            Language is detected once, from several stretches across VOD. Pick one if detection gets it wrong.
          </p>
        {/if}
        {#if speechModel && !speechModel.installed}
          <p class="faint small">{speechModel.id} downloads on first use ({size(speechModel.size)}), checked against its published SHA-256.</p>
        {/if}
        <div class="field">
          <span>Names and words to expect <span class="faint">· one each, spelled as transcript should have them</span></span>
          <ItemList bind:items={draft.profile.speech.vocabulary} placeholder="e.g. Sam" add="+ Add a name or word" columns={3} />
          <div>
            <button class="ghost small" onclick={addNames} disabled={!draft.profile.criteria.context.trim()}>
              Take names from notes about this VOD
            </button>
          </div>
        </div>
        <div class="row wrap">
          {#if app.gpu}
            <label class="check"><input type="checkbox" bind:checked={draft.profile.speech.use_gpu} /> Transcribe on GPU</label>
          {/if}
          <span class="faint small">Speech models folder: {draft.modelsDir || app.models_dir}</span>
          <button
            class="ghost small"
            onclick={async () => {
              const d = await pickFolder("Folder for speech models");
              if (d) draft.modelsDir = d;
            }}>Change…</button>
          {#if draft.modelsDir}<button class="ghost small" onclick={() => (draft.modelsDir = "")}>Default</button>{/if}
        </div>
      {:else}
        <div class="row">
          <input type="text" readonly value={transcriptPath} placeholder="A transcript JSON with word timings" />
          <button
            onclick={async () => {
              const f = await pickFile("Choose a transcript", "Transcript", ["json"]);
              if (f) transcriptPath = f;
            }}>Choose…</button>
        </div>
        <p class="faint small">VODStudio's own JSON, or another recognizer's with word timings (faster-whisper, WhisperX).</p>
      {/if}
    </Section>

    <Section step="5" title="Outputs" hint="Timelines point at original VOD with in and out points, so every cut can be extended in your editor.">
      <div class="outputs">
        <div class="out">
          <label class="check">
            <input type="checkbox" bind:checked={() => !!montage, (on) => setOutput(draft.profile, outputs.montage(), on)} />
            <b>Montage timeline</b>
          </label>
          <p class="faint small">Best highlights until length is reached, played in VOD order.</p>
          {#if montage}
            <div class="grid2">
              <label class="field">
                <span>Length (m:ss)</span>
                <input type="text" value={montageText} oninput={(e) => setMontageLength(e.currentTarget.value)} />
              </label>
              <div class="field">
                <span>Bumper between moments</span>
                <div class="row">
                  <input type="text" readonly value={bumperPath ? basename(bumperPath) : ""} placeholder="none" />
                  <button
                    class="small"
                    onclick={async () => {
                      const f = await pickFile("Choose a bumper clip", "Video", ["mp4", "mov", "mkv", "webm"]);
                      if (f) setBumper(f);
                    }}>Choose…</button>
                  {#if bumperPath}<button class="ghost small" onclick={() => setBumper(null)}>✕</button>{/if}
                </div>
              </div>
            </div>
            {#if bumperPath}
              <label class="check small"><input type="checkbox" bind:checked={montage.bumper.at_ends} /> Also at start and end</label>
            {/if}
          {/if}
        </div>
        <div class="out">
          <label class="check">
            <input type="checkbox" bind:checked={() => !!selects, (on) => setOutput(draft.profile, outputs.selects(), on)} />
            <b>Selects timeline</b>
          </label>
          <p class="faint small">Every moment, highlights first, a marker on each: a pool to build an edit from.</p>
          {#if selects}
            <label class="field narrow"><span>Gap between moments (s)</span><input type="number" min="0" step="0.5" bind:value={selects.gap_s} /></label>
          {/if}
        </div>
        <div class="out">
          <b>Moment list</b>
          <div class="row wrap">
            {#each listFormats as [format, name]}
              <label class="check">
                <input
                  type="checkbox"
                  bind:checked={() => hasOutput(draft.profile, outputs.text(format)),
                  (on) => setOutput(draft.profile, outputs.text(format), on)}
                />
                {name}
              </label>
            {/each}
            <span class="faint small">Job file always keeps them.</span>
          </div>
        </div>
        <div class="out">
          <b>Transcript files</b>
          <div class="row wrap">
            {#each transcriptFormats as [format, name]}
              <label class="check">
                <input
                  type="checkbox"
                  bind:checked={() => hasOutput(draft.profile, outputs.transcript(format)),
                  (on) => setOutput(draft.profile, outputs.transcript(format), on)}
                />
                {name}
              </label>
            {/each}
          </div>
        </div>
      </div>

      <div class="field">
        <span>Output folder</span>
        <div class="row">
          <input type="text" readonly value={outputDir} />
          <button
            onclick={async () => {
              const d = await pickFolder("Where to put this VOD's output folder");
              if (d) draft.outputBase = d;
            }}>Change…</button>
          {#if draft.outputBase}<button class="ghost" onclick={() => (draft.outputBase = "")}>Next to VOD</button>{/if}
        </div>
        <div class="tree mono faint">
          <span>{folder}/</span>
          <span>  {folder}.vodstudio   job file: results, settings and log (open it in VODStudio)</span>
          <span>  Edit/      timelines</span>
          <span>  Analysis/  moment lists and transcript files</span>
          <span>  Work/      audio, transcript and model answers, reused next time</span>
        </div>
      </div>
    </Section>

    <Section title="Advanced" collapsible open={false}>
      <div class="grid3">
        {#if judge}
          <label class="field"><span>Window length (s)</span><input type="number" min="30" step="10" bind:value={judge.window_s} /></label>
          <label class="field"><span>Window step (s)</span><input type="number" min="10" step="10" bind:value={judge.hop_s} /></label>
          <label class="field"><span>Picks per window</span><input type="number" min="1" max="5" step="1" bind:value={judge.picks_per_window} /></label>
        {/if}
        <label class="field"><span>Lowest score kept (1-5)</span><input type="number" min="1" max="5" step="1" bind:value={draft.profile.rank.min_score} /></label>
        <label class="field"><span>Merge moments closer than (s)</span><input type="number" min="0" step="1" bind:value={draft.profile.rank.dedupe_s} /></label>
        <label class="field"><span>Temperature</span><input type="number" min="0" max="1.5" step="0.1" bind:value={draft.profile.temperature} /></label>
        <label class="field"><span>Lead-in before quote (s)</span><input type="number" min="0" step="0.5" bind:value={draft.profile.trim.lead_in_s} /></label>
        <label class="field"><span>Kept after payoff (s)</span><input type="number" min="0" step="0.1" bind:value={draft.profile.trim.tail_s} /></label>
        <div class="grid2">
          <label class="field"><span>Shortest cut (s)</span><input type="number" min="1" step="1" bind:value={draft.profile.trim.min_len_s} /></label>
          <label class="field"><span>Longest cut (s)</span><input type="number" min="2" step="1" bind:value={draft.profile.trim.max_len_s} /></label>
        </div>
      </div>
    </Section>
  </div>

  <aside class="side">
    <div class="vod card">
      <label class="field">
        <span>Job name</span>
        <input type="text" bind:value={jobName} placeholder={folder} title="Output folder, job file and timelines take it" />
      </label>
      <h3 title={media.path}>{basename(media.path)}</h3>
      <div class="row wrap">
        <span class="chip">{clock(media.duration_s)}</span>
        {#if media.video}<span class="chip">{media.video.width}×{media.video.height}</span><span class="chip">{fps} fps</span>{/if}
        {#if media.audio}<span class="chip">{media.audio.channels === 1 ? "mono" : "stereo"} audio</span>{:else}<span class="chip danger">no audio</span>{/if}
      </div>
    </div>

    {#if previous}
      <div class="notice ok small">
        Output folder has results from an earlier run ({previous.moments} moments).
        <button class="small" onclick={() => onopenprevious(previous!.job_file ?? previous!.output_dir)}>Open them</button>
        <div class="faint">Running again reuses transcript and model answers that still fit these settings.</div>
      </div>
    {/if}

    <div class="card summary">
      <div class="kv">
        <span class="faint">Part</span>
        <span>{segment ? `${clock(segment.start)}-${clock(segment.end)} (${clock(segLength)})` : "whole VOD"}</span>
      </div>
      <div class="kv"><span class="faint">Highlights</span><span>{labels(true) || "none"}</span></div>
      {#if labels(false)}
        <div class="kv"><span class="faint">For review</span><span>{labels(false)}</span></div>
      {/if}
      <div class="kv"><span class="faint">Profile</span><span>{draft.profile.name || "—"}</span></div>
      <div class="kv"><span class="faint">Model</span><span>{draft.profile.model.model || "—"}</span></div>
      <div class="kv">
        <span class="faint">Transcript</span>
        <span>
          {transcriptSource === "file"
            ? basename(transcriptPath) || "—"
            : reused
              ? "from earlier run"
              : `whisper ${draft.profile.speech.model}`}
        </span>
      </div>
      <div class="kv"><span class="faint">Results in</span><span class="path" title={outputDir}>{outputDir}</span></div>

      {#if issues.length}
        <ul class="issues">
          {#each issues as i}<li>{i}</li>{/each}
        </ul>
      {/if}
      {#if confirmBig}
        <div class="notice danger small">
          This model needs more memory than is free right now. Close a game or other big programs first, or pick a
          smaller model. Start anyway?
          <div class="row">
            <button class="danger small" onclick={start}>Start anyway</button>
            <button class="ghost small" onclick={() => (confirmBig = false)}>Not now</button>
          </div>
        </div>
      {/if}
      <button class="primary start" onclick={start} disabled={issues.length > 0}>Find moments</button>
      <p class="faint small">Stop any time: finished steps are kept, and next run picks up from there.</p>
    </div>
  </aside>
</div>

<style>
  .setup {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 340px;
    gap: 20px;
    align-items: start;
  }
  .main {
    display: flex;
    flex-direction: column;
    gap: 16px;
  }
  .side {
    position: sticky;
    top: 80px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .vod h3 {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  video {
    width: 100%;
    border-radius: 8px;
    background: #000;
    max-height: 190px;
  }
  .wrap {
    flex-wrap: wrap;
  }
  .small {
    font-size: 12.5px;
  }
  .grow {
    flex: 1;
  }
  .narrow {
    max-width: 220px;
  }
  .choice {
    display: flex;
    gap: 22px;
  }
  .outputs {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }
  .out {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .tree {
    display: flex;
    flex-direction: column;
    white-space: pre;
    margin-top: 4px;
  }
  .kv {
    display: grid;
    grid-template-columns: 86px 1fr;
    gap: 8px;
    font-size: 13px;
  }
  .path {
    word-break: break-all;
  }
  .issues {
    margin: 0;
    padding-left: 18px;
    color: var(--warn);
    font-size: 13px;
  }
  .player {
    width: 100%;
    max-height: 380px;
    border-radius: 10px;
    background: #000;
  }
  .status {
    font-size: 13px;
    padding: 9px 12px;
    border-radius: 10px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .status.ok {
    border-color: #2b5a43;
  }
  .status.ok .mark {
    color: var(--ok);
    font-weight: 700;
  }
  .status.failed {
    border-color: #6a2d38;
  }
  .status.failed .mark {
    color: var(--danger);
    font-weight: 700;
  }
  .status.checking {
    border-color: var(--accent);
  }
  .warn-text {
    color: var(--warn);
  }
  .danger-text {
    color: var(--danger);
  }
  .spin {
    display: inline-block;
    animation: spin 1.2s linear infinite;
    color: var(--accent);
  }
  @keyframes spin {
    to {
      transform: rotate(360deg);
    }
  }
  .start {
    padding: 11px;
    font-size: 15px;
  }
</style>
