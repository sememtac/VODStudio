<script lang="ts">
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
    type Asks,
    type Fit,
    type Lead,
    type Profile,
    type Kind,
    type ModelRef,
    type ProbeInfo,
    type Resources,
    type RunRequest,
    type RunSummary,
    type AboutModel,
    type Span,
    type Held,
  } from "../lib/api";
  import { basename, clock, parent, parseClock, relative, size, stem } from "../lib/format";
  import { memory, planRun } from "../lib/memory.svelte";
  import { pickFile, pickFolder } from "../lib/pick";
  import { addressOf, needsKey, providerOf, runtimeName } from "../lib/providers.svelte";
  import { active, installs, setupOf } from "../lib/settings.svelte";
  import {
    hasOutput,
    minutes,
    namesFrom,
    outputs,
    setOutput,
    type Draft,
    type Montage,
    type Selects,
  } from "../lib/draft";

  let {
    app,
    vod,
    draft = $bindable(),
    segment: initial = null,
    transcript: initialTranscript = null,
    jobName: initialName = null,
    onstart,
    onopenprevious,
    onsettings,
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
    /** Opens Settings, where models are set up. */
    onsettings: () => void;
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

  // Models: one of those set up in Settings, which the settings in use say where each runs; so a profile saved
  // from here keeps no address another PC wouldn't have.
  const setUp = $derived(setupOf(draft.profile.model));
  const modelKey = (m: ModelRef) => `${m.provider}/${m.model}`;
  /** The models set up as `kind`, in the order Setup offers them. */
  const setUpAs = (kind: Kind) => (active.settings?.models ?? []).filter((m) => m.kinds.includes(kind));
  function pickModel(key: string) {
    const m = setUpAs("language").find((s) => modelKey(s.model) === key);
    if (!m) return;
    draft.profile.model = { ...m.model };
    draft.profile.base_url = null;
  }
  /** An API whose key isn't saved: no run can use it. */
  const keyMissing = $derived(
    needsKey(draft.profile.model.provider) && active.keys[draft.profile.model.provider] === null,
  );

  // Vision model: describes frames. The language model itself, or one set up as vision model, wherever it runs.
  const visionChoices = $derived(setUpAs("vision").filter((m) => modelKey(m.model) !== modelKey(draft.profile.model)));
  const readsScreen = $derived(draft.profile.check.on && draft.profile.check.screen);
  // What carries a video's moments: which sense proposes them (the first pass reads its lines).
  const leads: { id: Lead; label: string; hint: string }[] = [
    { id: "shown", label: "Actions", hint: "Focus on actions and graphics." },
    { id: "said", label: "Words", hint: "Focus on spoken dialogues and commentaries." },
    { id: "both", label: "Both", hint: "Focus on both actions and dialogues." },
  ];
  /** What is shown leads, alone or with what is said: the whole video is watched. */
  const watches = $derived(draft.profile.lead !== "said");
  /** The model that would describe frames (none: nothing asks for the picture). */
  const eyes = $derived(watches || readsScreen ? (draft.profile.vision ?? draft.profile.model) : null);
  const visionKey = $derived(!eyes ? "" : draft.profile.vision ? modelKey(draft.profile.vision) : "same");
  // What the choice asks of the models for this video (or the part of it picked), as the engine counts it.
  let asks = $state<Asks | null>(null);
  let asksAsked = 0;
  $effect(() => {
    void [draft.profile.lead, draft.profile.seeing.every_s, JSON.stringify(draft.profile.strategy)];
    const seconds = segLength;
    const profile = untrack(() => $state.snapshot(draft.profile)) as Profile;
    const n = ++asksAsked;
    api.asks(profile, seconds).then(
      (answer) => {
        if (n === asksAsked) asks = answer;
      },
      () => {},
    );
  });
  const visionSetUp = $derived(visionKey === "" || visionKey === "same" || visionChoices.some((m) => modelKey(m.model) === visionKey));
  function pickVision(key: string) {
    if (key === "") {
      draft.profile.check.screen = false;
      return;
    }
    // With what is said leading, the picture is the second look's (a closer look around each pick); a watch needs
    // its model whatever a second look does.
    if (!watches) {
      draft.profile.check.on = true;
      draft.profile.check.screen = true;
    }
    const m = visionChoices.find((s) => modelKey(s.model) === key);
    draft.profile.vision = m ? { ...m.model } : null;
    // Where it runs comes from the settings, as the language model's does.
    draft.profile.vision_base_url = null;
  }
  /** Where the vision model runs: where it is set up (or the profile says), else the language model's address. */
  const eyesAddress = $derived(
    draft.profile.vision
      ? (setupOf(draft.profile.vision)?.base_url ?? draft.profile.vision_base_url ?? null)
      : (setUp?.base_url ?? draft.profile.base_url ?? null),
  );
  // That model's sight, asked for nothing (null: not asked, or no answer): whether it reads pictures, as its runtime
  // says (null: the runtime can't say, and a run asks the model itself), and whether it runs on this machine.
  let sight = $state<AboutModel | null>(null);
  let seesAsked = 0;
  $effect(() => {
    const model = eyes ? { ...eyes } : null;
    const address = eyesAddress;
    const n = ++seesAsked;
    sight = null;
    if (!model?.model) return;
    api.aboutModel(model.provider, address, model.model).then(
      (answer) => {
        if (n === seesAsked) sight = answer;
      },
      () => {},
    );
  });
  const sees = $derived(sight?.can ? sight.can.includes("vision") : null);
  /** Frames leave this machine for the model that describes them. */
  const framesLeave = $derived(sight?.local === false);
  /** Where they go then: an API by its name, a server by its address. */
  const eyesAt = $derived.by(() => {
    if (!eyes) return "";
    const address = eyesAddress;
    const named = runtimeName(eyes.provider, address);
    if (!providerOf(eyes.provider)?.local) return named;
    try {
      return new URL(addressOf(eyes.provider, address)).host;
    } catch {
      return named;
    }
  });

  let fit = $state<Fit | null>(null);
  let resources = $state<Resources | null>(null);
  $effect(() => {
    const bytes = setUp?.size_bytes ?? null;
    api.resources(bytes).then((r) => {
      resources = r.resources;
      fit = r.fit;
    });
  });
  const freeVram = $derived(
    resources?.gpus.reduce((best, g) => Math.max(best, g.total_mb - g.used_mb), 0) ?? 0,
  );

  // Speech models: which are already downloaded.
  let speech = $state<Held[]>([]);
  let speechAsked = 0;
  // Again when the settings change or a download ends (Settings opens over this screen).
  $effect(() => {
    void active.settings;
    void installs.speech.id;
    const n = ++speechAsked;
    api.catalogHeld({ at: "speech_folder" }, "speech").then((s) => {
      if (n === speechAsked) speech = s;
    });
  });
  const speechModel = $derived(speech.find((s) => s.id === draft.profile.speech.model));
  /** The profile's speech model is one the settings in use offer (or the list isn't read yet). */
  const speechSetUp = $derived(!speech.length || !!speechModel?.offered);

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
    const speech = $state.snapshot(draft.profile.speech);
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
  /** The output folder in the file manager; before a run makes it, the folder it goes in. */
  async function openOutput() {
    const at = await api.pickerStart(outputDir);
    if (at) await api.openPath(at);
  }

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
        ? { id: speechModel.id, bytes: speechModel.size ?? 0, gpu: app.gpu && (active.settings?.speech.use_gpu ?? true) }
        : null,
      llm: setUp?.size_bytes ? { id: setUp.model.model, bytes: setUp.size_bytes } : null,
      freeVramMb: freeVram,
    });
    memory.done = [];
  });

  /** What Start sends: this VOD (or part of it), where its results go, and the profile as edited; the settings in
   *  use fill in the rest (where a model set up there runs, GPU use, the speech models folder). */
  const request = $derived<RunRequest>({
    vod: media.path,
    job_name: jobName.trim() || null,
    segment,
    output_base: draft.outputBase || null,
    transcript: transcriptSource === "file" ? transcriptPath : null,
    models_dir: null,
    ...$state.snapshot(draft.profile),
    base_url: setUp ? null : (draft.profile.base_url ?? null),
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
  const issues = $derived([
    ...problems,
    ...(keyMissing ? [`No API key saved for ${runtimeName(draft.profile.model.provider)}: add one in Settings.`] : []),
    ...(eyes && eyes.provider !== draft.profile.model.provider && needsKey(eyes.provider) && active.keys[eyes.provider] === null
      ? [`No API key saved for ${runtimeName(eyes.provider)}, where the vision model runs: add one in Settings.`]
      : []),
    ...(eyes && sees === false ? [`${eyes.model} can't read pictures: pick another vision model.`] : []),
    ...(montageBad ? ["Montage length isn't a time (m:ss)."] : []),
  ]);
  let confirmBig = $state(false);

  async function start() {
    if ((await checkRequest(request)).length || montageBad) return;
    if (fit?.fit === "too_big" && !confirmBig) {
      confirmBig = true;
      return;
    }
    onstart(await api.withSettings(request));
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
      title="What carries the moments"
      hint="Which sense proposes them. A second look reads both, whichever leads."
    >
      <div class="leads">
        {#each leads as l}
          <label class="check">
            <input type="radio" value={l.id} bind:group={draft.profile.lead} />
            <span><b>{l.label}</b> <span class="faint small">{l.hint}</span></span>
          </label>
        {/each}
      </div>
      {#if asks}
        <p class="faint small">
          This video: {asks.windows ? `${asks.windows.toLocaleString()} windows to judge` : "transcript read in long chunks"}{#if asks.watch}, after
            {asks.watch.toLocaleString()} sets of frames to watch (each takes several times as long as a window){/if}.
        </p>
      {/if}
    </Section>

    <Section
      step="4"
      title="Models"
      hint={judge
        ? `Language model reads transcript ${span(judge.window_s)} at a time, every ${span(judge.hop_s)}, and picks ${picks} in each.`
        : "Language model reads transcript in long chunks."}
    >
      {#snippet aside()}<button class="ghost small" onclick={onsettings}>Set up models…</button>{/snippet}
      <div class="grid2">
        <label class="field">
          <span>Language model</span>
          <select value={modelKey(draft.profile.model)} onchange={(e) => pickModel(e.currentTarget.value)}>
            {#if !setUp}
              <option value={modelKey(draft.profile.model)}>
                {draft.profile.model.model ? `${draft.profile.model.model} (not set up on this PC)` : "None picked"}
              </option>
            {/if}
            {#each setUpAs("language") as m}
              <option value={modelKey(m.model)}>
                {m.model.model} · {runtimeName(m.model.provider, m.base_url)}{m.size_bytes ? ` · ${size(m.size_bytes)}` : ""}
              </option>
            {/each}
          </select>
        </label>
        <label class="field">
          <span>Speech model</span>
          <select bind:value={draft.profile.speech.model} disabled={transcriptSource === "file"}>
            {#if !speechSetUp}
              <option value={draft.profile.speech.model}>{draft.profile.speech.model} (not set up on this PC)</option>
            {/if}
            {#each speech.filter((s) => s.offered) as s}
              <option value={s.id}>{[s.id, size(s.size), s.about, s.downloaded ? "downloaded" : ""].filter(Boolean).join(" · ")}</option>
            {/each}
          </select>
        </label>
        <label class="field">
          <span>Vision model</span>
          <select value={visionKey} onchange={(e) => pickVision(e.currentTarget.value)}>
            {#if !watches}<option value="">None</option>{/if}
            <option value="same">Same as language model</option>
            {#if !visionSetUp && draft.profile.vision}
              <option value={visionKey}>{draft.profile.vision.model} (not set up on this PC)</option>
            {/if}
            {#each visionChoices as m}
              <option value={modelKey(m.model)}>{m.model.model}{m.size_bytes ? ` · ${size(m.size_bytes)}` : ""}</option>
            {/each}
          </select>
        </label>
      </div>
      {#if eyes}
        <p class="faint small">
          {#if watches}Vision model watches whole video and describes its frames.{/if}
          {#if readsScreen}Second look gets a closer look at frames around each pick.{/if}
          {#if draft.profile.vision && !framesLeave}Models take turns in memory.{/if}
        </p>
        {#if framesLeave}
          <!-- The request to check is for a runtime that can't say; one that says is believed, or warned about below. -->
          <div class="notice small">
            Video frames will be sent to {eyesAt}: {eyes.model} for processing.
            {#if sees === null}Please ensure the model or API has vision support.{/if}
          </div>
        {/if}
        {#if sees === false}
          <div class="notice warn small">
            {eyes.model} can't read pictures: pick a vision model{watches ? "" : ", or None"}.
            <button class="small" onclick={onsettings}>Set one up</button>
          </div>
        {/if}
      {/if}
      {#if !setUpAs("language").length}
        <div class="notice small">
          No language models set up yet. <button class="small" onclick={onsettings}>Set one up</button>
        </div>
      {:else if !setUp && draft.profile.model.model}
        <div class="notice warn small">
          This profile's model isn't set up in Settings: pick one above, or set it up there.
          <button class="small" onclick={onsettings}>Settings</button>
        </div>
      {/if}
      {#if speechModel && !speechModel.downloaded && transcriptSource === "whisper"}
        <p class="faint small">{speechModel.id} downloads on first use ({size(speechModel.size)}), checked against its published SHA-256.</p>
      {/if}
      {#if setUp?.size_bytes && fit}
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

    <Section step="5" title="Transcript" hint="What is said, as text with a time for every word.">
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
              ? "A transcript of the whole VOD from an earlier run, made with the speech settings below, is cut to this part"
              : "A transcript of this VOD from an earlier run, made with the speech settings below, is reused"}
            ({reused}). Delete that file to transcribe again.
          {:else}
            This VOD already has a transcript from an earlier run, made with the speech settings below
            ({relative(reused, outputDir)}): it's reused. Delete that file to transcribe again.
          {/if}
          <button class="ghost small" onclick={() => api.openPath(reused!, true)}>Show it</button>
        </div>
      {/if}
      {#if transcriptSource === "whisper"}
        <label class="field narrow">
          <span>Language</span>
          <select
            bind:value={() => draft.profile.speech.language ?? "", (v) => (draft.profile.speech.language = v || null)}
          >
            {#each languages as [code, name]}<option value={code}>{name}</option>{/each}
          </select>
        </label>
        {#if !draft.profile.speech.language}
          <p class="faint small">
            Language is detected once, from several stretches across VOD. Pick one if detection gets it wrong.
          </p>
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
      {:else}
        <div class="row">
          <input type="text" readonly value={transcriptPath} placeholder="A transcript JSON with word timings" />
          <button
            onclick={async () => {
              const f = await pickFile(
                "Choose a transcript",
                [{ name: "Transcript", extensions: ["json"] }],
                transcriptPath || parent(media.path),
              );
              if (f) transcriptPath = f;
            }}>Choose…</button>
        </div>
        <p class="faint small">VODStudio's own JSON, or another recognizer's with word timings (faster-whisper, WhisperX).</p>
      {/if}
    </Section>

    <Section step="6" title="Outputs" hint="Timelines point at original VOD with in and out points, so every cut can be extended in your editor.">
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
                      const f = await pickFile(
                        "Choose a bumper clip",
                        [{ name: "Video", extensions: ["mp4", "mov", "mkv", "webm"] }],
                        bumperPath || parent(media.path),
                      );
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
              // In the folder the output folder goes in.
              const d = await pickFolder("Where to put this VOD's output folder", draft.outputBase || parent(media.path));
              if (d) draft.outputBase = d;
            }}>Change…</button>
          <button class="ghost" onclick={openOutput} title="In the file manager (the folder it goes in, until a run makes it)">Open</button>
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
      <div class="grid3">
        <label class="field">
          <span>Seconds between watched frames</span>
          <input type="number" min="1" max="60" step="1" bind:value={draft.profile.seeing.every_s} disabled={!watches} />
        </label>
      </div>
      <label class="field">
        <span>What vision model reports about a frame</span>
        <textarea
          rows="3"
          bind:value={draft.profile.seeing.instruction}
          placeholder="Built in: things, people, activities, on-screen graphics, any other visual information"
        ></textarea>
      </label>
      <label class="check">
        <input type="checkbox" bind:checked={draft.profile.check.on} />
        <b>Second look at each pick</b>
      </label>
      <p class="faint small">
        Model reads around each pick again, knowing earlier picks. Picks where both looks disagree leave the montage
        and stay in lists, for review. One more request per pick. With a vision model (step 4), it also reads what was
        on screen.
      </p>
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
      <div class="kv">
        <span class="faint">Moments from</span>
        <span>{leads.find((l) => l.id === draft.profile.lead)?.label.toLowerCase() ?? "—"}</span>
      </div>
      <div class="kv"><span class="faint">Model</span><span>{draft.profile.model.model || "—"}</span></div>
      {#if eyes && draft.profile.vision}
        <div class="kv"><span class="faint">Vision</span><span>{eyes.model}</span></div>
      {/if}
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
  .narrow {
    max-width: 220px;
  }
  .choice {
    display: flex;
    gap: 22px;
  }
  .leads {
    display: grid;
    gap: 6px;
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
  .start {
    padding: 11px;
    font-size: 15px;
  }
</style>
