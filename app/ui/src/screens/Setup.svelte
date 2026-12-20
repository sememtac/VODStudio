<script lang="ts">
  import { open } from "@tauri-apps/plugin-dialog";
  import Section from "../components/Section.svelte";
  import {
    api,
    mediaUrl,
    type AppInfo,
    type Fit,
    type ModelInfo,
    type ProbeInfo,
    type Resources,
    type RunRequest,
    type SpeechModel,
  } from "../lib/api";
  import { basename, clock, errorText, size, stem } from "../lib/format";
  import { buildRequest, criteriaFor, namesFrom, problems, type Provider, type Settings } from "../lib/settings";

  let {
    app,
    vod,
    settings = $bindable(),
    onstart,
    onopenprevious,
  }: {
    app: AppInfo;
    vod: ProbeInfo;
    settings: Settings;
    onstart: (r: RunRequest) => void;
    onopenprevious: (dir: string) => void;
  } = $props();

  const media = $derived(vod.media);
  const preset = $derived(app.presets.find((p) => p.id === settings.presetId) ?? app.presets[0]);

  const providers: { id: Provider; label: string; url: string }[] = [
    { id: "ollama", label: "Ollama (local)", url: "http://127.0.0.1:11434 (default)" },
    { id: "lmstudio", label: "LM Studio (local)", url: "http://127.0.0.1:1234/v1 (default)" },
    { id: "llamacpp", label: "llama.cpp server (local)", url: "http://127.0.0.1:8080/v1 (default)" },
    { id: "custom", label: "Other server (OpenAI-compatible)", url: "http://host:port/v1 (required)" },
  ];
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

  // Model: the connection check lists what the provider has.
  let models = $state<ModelInfo[]>([]);
  let modelsError = $state("");
  let checking = $state(false);
  let checkedFor = $state("");

  async function checkModels() {
    checking = true;
    modelsError = "";
    const key = `${settings.provider}|${settings.baseUrl}`;
    try {
      models = await api.listModels(settings.provider, settings.baseUrl.trim() || null);
      if (models.length && !models.some((m) => m.id === settings.model)) settings.model = models[0].id;
    } catch (e) {
      models = [];
      modelsError = errorText(e);
    } finally {
      // Checked for these settings, even when it failed: the button checks again (no retry loop).
      checkedFor = key;
      checking = false;
    }
  }

  $effect(() => {
    // Check once on arrival and again whenever the provider or its address changes.
    const key = `${settings.provider}|${settings.baseUrl}`;
    if (key !== checkedFor && !checking) {
      const timer = setTimeout(checkModels, 300);
      return () => clearTimeout(timer);
    }
  });

  const selectedModel = $derived(models.find((m) => m.id === settings.model) ?? null);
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
    const dir = settings.modelsDir || null;
    api.speechModels(dir).then((s) => (speech = s));
  });
  const speechModel = $derived(speech.find((s) => s.id === settings.speechModel));

  // The prompt the model will get.
  let showPrompt = $state(false);
  let promptText = $state("");
  $effect(() => {
    if (!showPrompt) return;
    const criteria = criteriaFor(settings, app);
    api.systemPrompt(criteria).then((t) => (promptText = t));
  });

  let outputDir = $state("");
  $effect(() => {
    const base = settings.outputBase || null;
    api.outputDir(media.path, base).then((d) => (outputDir = d));
  });

  const issues = $derived(problems(settings));
  let confirmBig = $state(false);

  function start() {
    if (issues.length) return;
    if (fit?.fit === "too_big" && !confirmBig) {
      confirmBig = true;
      return;
    }
    onstart(buildRequest($state.snapshot(settings), app, media.path));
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
    const have = settings.vocabulary
      .split(",")
      .map((w) => w.trim())
      .filter(Boolean);
    const merged = [...new Set([...have, ...namesFrom(settings.context)])];
    settings.vocabulary = merged.join(", ");
  }

  const fps = $derived(
    media.video ? Math.round((media.video.frame_rate.num / media.video.frame_rate.den) * 100) / 100 : 0,
  );
</script>

<div class="setup">
  <div class="main">
    <Section step="1" title="What should it find?" hint="Pick a starting point, then tell it about your stream.">
      <div class="presets">
        {#each app.presets as p}
          <button class="preset" class:selected={p.id === settings.presetId} onclick={() => (settings.presetId = p.id)}>
            <span class="pname">{p.name}</span>
            <span class="pdesc muted">{p.description}</span>
          </button>
        {/each}
      </div>
      <div class="row wrap">
        <span class="faint small">Categories:</span>
        {#each preset.categories as c}<span class="chip accent" title={c.description}>{c.label}</span>{/each}
      </div>

      <label class="field">
        <span>About this stream <b class="tip">· the biggest help for small models</b></span>
        <textarea
          rows="4"
          bind:value={settings.context}
          placeholder="Who's usually on stream, the game, running jokes, names the transcript might mishear. e.g. A co-op survival stream. The streamer is Sam; regulars on voice are Alex and Jordan. Running joke: the cursed shovel."
        ></textarea>
      </label>

      <div class="grid3">
        <label class="field">
          <span>Shortest moment (s)</span>
          <input type="number" min="1" max="120" step="1" bind:value={settings.minLength} />
        </label>
        <label class="field">
          <span>Longest moment (s)</span>
          <input type="number" min="2" max="300" step="1" bind:value={settings.maxLength} />
        </label>
        <div class="field">
          <span>&nbsp;</span>
          <button class="ghost" onclick={() => (showPrompt = !showPrompt)}>
            {showPrompt ? "Hide the prompt" : "See or rewrite the prompt"}
          </button>
        </div>
      </div>

      {#if showPrompt}
        <div class="prompt">
          <label class="check">
            <input type="checkbox" bind:checked={settings.useCustomPrompt} />
            Write my own criteria (the transcript format and answer rules are still added)
          </label>
          {#if settings.useCustomPrompt}
            <textarea
              rows="8"
              bind:value={settings.customPrompt}
              placeholder="Describe what to find, the categories (their ids must match the preset's) and a strict 1-5 scale."
            ></textarea>
          {/if}
          <span class="faint small">What the model gets:</span>
          <pre class="mono">{promptText}</pre>
        </div>
      {/if}
    </Section>

    <Section step="2" title="Which model reads the transcript?" hint="It reads two minutes at a time and picks the best moment in each.">
      <div class="grid2">
        <label class="field">
          <span>Runs on</span>
          <select bind:value={settings.provider}>
            {#each providers as p}<option value={p.id}>{p.label}</option>{/each}
          </select>
        </label>
        <label class="field">
          <span>Address</span>
          <input
            type="text"
            bind:value={settings.baseUrl}
            placeholder={providers.find((p) => p.id === settings.provider)?.url}
          />
        </label>
      </div>
      <div class="row">
        <label class="field grow">
          <span>Model</span>
          {#if models.length}
            <select bind:value={settings.model}>
              {#each models as m}<option value={m.id}>{m.id} {m.size_bytes ? `· ${size(m.size_bytes)}` : ""}</option>{/each}
            </select>
          {:else}
            <input type="text" bind:value={settings.model} placeholder="model name, e.g. qwen3.5:9b" />
          {/if}
        </label>
        <div class="field">
          <span>&nbsp;</span>
          <button onclick={checkModels} disabled={checking}>{checking ? "Checking…" : "Check connection"}</button>
        </div>
      </div>
      {#if modelsError}
        <div class="notice danger small">
          {modelsError}
          {#if settings.provider === "ollama"}
            <div class="muted">Is Ollama running? Get it from ollama.com, then pull a model, e.g. <span class="mono">ollama pull qwen3.5:9b</span>.</div>
          {/if}
        </div>
      {:else if checkedFor && !models.length}
        <div class="notice warn small">Connected, but no models are installed there yet.</div>
      {/if}
      {#if selectedModel && fit}
        <div class="row wrap">
          {#if fit.fit === "gpu"}
            <span class="chip ok">Fits on the GPU</span>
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

    <Section step="3" title="Transcript" hint="Moments are found in what's said, so it all starts with a transcript.">
      <div class="choice">
        <label class="check">
          <input type="radio" value="whisper" bind:group={settings.transcriptSource} disabled={!app.whisper} />
          Transcribe it here {app.whisper ? "" : "(not in this build)"}
        </label>
        <label class="check">
          <input type="radio" value="file" bind:group={settings.transcriptSource} />
          Use a transcript I already have
        </label>
      </div>

      {#if settings.transcriptSource === "whisper"}
        <div class="grid2">
          <label class="field">
            <span>Speech model</span>
            <select bind:value={settings.speechModel}>
              {#each speech as s}
                <option value={s.id}>{s.id} · {size(s.size)} · {speechNotes[s.id] ?? ""}{s.installed ? " · downloaded" : ""}</option>
              {/each}
            </select>
          </label>
          <label class="field">
            <span>Language</span>
            <select bind:value={settings.language}>
              {#each languages as [code, name]}<option value={code}>{name}</option>{/each}
            </select>
          </label>
        </div>
        {#if speechModel && !speechModel.installed}
          <p class="faint small">{speechModel.id} downloads on first use ({size(speechModel.size)}), checked against its published SHA-256.</p>
        {/if}
        <label class="field">
          <span>Names and words to expect (comma-separated)</span>
          <div class="row">
            <input type="text" bind:value={settings.vocabulary} placeholder="Sam, Alex, Jordan, game terms…" />
            <button class="small" onclick={addNames} disabled={!settings.context.trim()}>Take names from my notes</button>
          </div>
        </label>
        <div class="row wrap">
          {#if app.gpu}
            <label class="check"><input type="checkbox" bind:checked={settings.useGpu} /> Transcribe on the GPU</label>
          {/if}
          <span class="faint small">Speech models folder: {settings.modelsDir || app.models_dir}</span>
          <button
            class="ghost small"
            onclick={async () => {
              const d = await pickFolder("Folder for speech models");
              if (d) settings.modelsDir = d;
            }}>Change…</button>
          {#if settings.modelsDir}<button class="ghost small" onclick={() => (settings.modelsDir = "")}>Default</button>{/if}
        </div>
      {:else}
        <div class="row">
          <input type="text" readonly value={settings.transcriptPath} placeholder="A transcript JSON with word timings" />
          <button
            onclick={async () => {
              const f = await pickFile("Choose a transcript", "Transcript", ["json"]);
              if (f) settings.transcriptPath = f;
            }}>Choose…</button>
        </div>
        <p class="faint small">VODStudio's own JSON, or another recognizer's with word timings (faster-whisper, WhisperX).</p>
      {/if}
    </Section>

    <Section step="4" title="Outputs" hint="Timelines point at the original VOD with in and out points, so every cut can be extended in the editor.">
      <div class="outputs">
        <div class="out">
          <label class="check"><input type="checkbox" bind:checked={settings.montage} /> <b>Montage timeline</b></label>
          <p class="faint small">The best moments until the length is reached, played in stream order.</p>
          {#if settings.montage}
            <div class="grid2">
              <label class="field"><span>Length (m:ss)</span><input type="text" bind:value={settings.montageLength} /></label>
              <div class="field">
                <span>Bumper between moments</span>
                <div class="row">
                  <input type="text" readonly value={settings.bumperPath ? basename(settings.bumperPath) : ""} placeholder="none" />
                  <button
                    class="small"
                    onclick={async () => {
                      const f = await pickFile("Choose a bumper clip", "Video", ["mp4", "mov", "mkv", "webm"]);
                      if (f) settings.bumperPath = f;
                    }}>Choose…</button>
                  {#if settings.bumperPath}<button class="ghost small" onclick={() => (settings.bumperPath = "")}>✕</button>{/if}
                </div>
              </div>
            </div>
            {#if settings.bumperPath}
              <label class="check small"><input type="checkbox" bind:checked={settings.bumperAtEnds} /> Also at the start and the end</label>
            {/if}
          {/if}
        </div>
        <div class="out">
          <label class="check"><input type="checkbox" bind:checked={settings.selects} /> <b>Selects timeline</b></label>
          <p class="faint small">Every moment, best first, with a marker on each: the pool to build an edit from.</p>
          {#if settings.selects}
            <label class="field narrow"><span>Gap between moments (s)</span><input type="number" min="0" step="0.5" bind:value={settings.selectsGap} /></label>
          {/if}
        </div>
        <div class="out">
          <b>Moment list</b>
          <div class="row wrap">
            <label class="check"><input type="checkbox" bind:checked={settings.listMarkdown} /> Markdown</label>
            <label class="check"><input type="checkbox" bind:checked={settings.listCsv} /> CSV</label>
            <span class="faint small">JSON is always written.</span>
          </div>
        </div>
        <div class="out">
          <b>Transcript files</b>
          <div class="row wrap">
            <label class="check"><input type="checkbox" bind:checked={settings.transcriptSrt} /> SRT</label>
            <label class="check"><input type="checkbox" bind:checked={settings.transcriptVtt} /> VTT</label>
            <label class="check"><input type="checkbox" bind:checked={settings.transcriptTxt} /> Text</label>
            <label class="check"><input type="checkbox" bind:checked={settings.transcriptJson} /> JSON</label>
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
              if (d) settings.outputBase = d;
            }}>Change…</button>
          {#if settings.outputBase}<button class="ghost" onclick={() => (settings.outputBase = "")}>Next to the VOD</button>{/if}
        </div>
        <div class="tree mono faint">
          <span>{stem(media.path)}/</span>
          <span>  Edit/      timelines</span>
          <span>  Analysis/  moment lists, transcript, run report</span>
          <span>  Work/      audio, transcript and model answers, reused next time</span>
        </div>
      </div>
    </Section>

    <Section title="Advanced" collapsible open={false}>
      <div class="grid3">
        <label class="field"><span>Window length (s)</span><input type="number" min="30" step="10" bind:value={settings.windowS} /></label>
        <label class="field"><span>Window step (s)</span><input type="number" min="10" step="10" bind:value={settings.hopS} /></label>
        <label class="field"><span>Picks per window</span><input type="number" min="1" max="5" step="1" bind:value={settings.picksPerWindow} /></label>
        <label class="field"><span>Lowest score kept (1-5)</span><input type="number" min="1" max="5" step="1" bind:value={settings.minScore} /></label>
        <label class="field"><span>Merge moments closer than (s)</span><input type="number" min="0" step="1" bind:value={settings.dedupeS} /></label>
        <label class="field"><span>Temperature</span><input type="number" min="0" max="1.5" step="0.1" bind:value={settings.temperature} /></label>
        <label class="field"><span>Lead-in before the quote (s)</span><input type="number" min="0" step="0.5" bind:value={settings.leadIn} /></label>
        <label class="field"><span>Kept after the payoff (s)</span><input type="number" min="0" step="0.1" bind:value={settings.tail} /></label>
        <div class="grid2">
          <label class="field"><span>Shortest cut (s)</span><input type="number" min="1" step="1" bind:value={settings.minCut} /></label>
          <label class="field"><span>Longest cut (s)</span><input type="number" min="2" step="1" bind:value={settings.maxCut} /></label>
        </div>
      </div>
    </Section>
  </div>

  <aside class="side">
    <div class="vod card">
      <h3 title={media.path}>{basename(media.path)}</h3>
      <div class="row wrap">
        <span class="chip">{clock(media.duration_s)}</span>
        {#if media.video}<span class="chip">{media.video.width}×{media.video.height}</span><span class="chip">{fps} fps</span>{/if}
        {#if media.audio}<span class="chip">{media.audio.channels === 1 ? "mono" : "stereo"} audio</span>{:else}<span class="chip danger">no audio</span>{/if}
      </div>
      {#if vod.playable}
        <!-- svelte-ignore a11y_media_has_caption -->
        <video src={mediaUrl(media.path)} preload="metadata" controls></video>
      {:else}
        <p class="faint small">No preview for this format here; your editor plays it fine.</p>
      {/if}
    </div>

    {#if vod.previous}
      <div class="notice ok small">
        This VOD has results from an earlier run ({vod.previous.moments} moments).
        <button class="small" onclick={() => onopenprevious(vod.previous!.output_dir)}>Open them</button>
        <div class="faint">Running again reuses the transcript and model answers that still fit the settings.</div>
      </div>
    {/if}

    <div class="card summary">
      <div class="kv"><span class="faint">Finds</span><span>{preset.name}</span></div>
      <div class="kv"><span class="faint">Model</span><span>{settings.model || "—"}</span></div>
      <div class="kv">
        <span class="faint">Transcript</span>
        <span>{settings.transcriptSource === "file" ? basename(settings.transcriptPath) || "—" : `whisper ${settings.speechModel}`}</span>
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
      <p class="faint small">You can stop it any time; finished steps are kept and the next run picks up from there.</p>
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
  .presets {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 10px;
  }
  .preset {
    text-align: left;
    display: flex;
    flex-direction: column;
    gap: 4px;
    padding: 12px;
    background: var(--panel-2);
    border-radius: 10px;
  }
  .preset.selected {
    border-color: var(--accent);
    background: #241f3a;
  }
  .pname {
    font-weight: 600;
  }
  .pdesc {
    font-size: 12.5px;
  }
  .tip {
    font-weight: 500;
    color: #b9a8ff;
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
  .prompt {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  pre {
    margin: 0;
    max-height: 260px;
    overflow: auto;
    white-space: pre-wrap;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    color: var(--muted);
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
  .start {
    padding: 11px;
    font-size: 15px;
  }
</style>
