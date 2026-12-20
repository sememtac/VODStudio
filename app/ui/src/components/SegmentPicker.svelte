<script lang="ts">
  import { clock, parseClock } from "../lib/format";

  // The part of a VOD to process: two handles on one track under the player (dragging one shows its frame), the
  // playhead between them, and typed times for precision.
  let {
    duration,
    start = $bindable(),
    end = $bindable(),
    video = null,
  }: { duration: number; start: number; end: number; video?: HTMLVideoElement | null } = $props();

  /** The shortest part worth a run, in seconds. */
  const shortest = $derived(Math.min(10, duration));
  const whole = $derived(start <= 0.05 && end >= duration - 0.05);
  const step = $derived(duration > 600 ? 1 : 0.1);
  let playhead = $state(0);

  $effect(() => {
    if (!video) return;
    const v = video;
    const update = () => (playhead = v.currentTime);
    v.addEventListener("timeupdate", update);
    v.addEventListener("seeked", update);
    return () => {
      v.removeEventListener("timeupdate", update);
      v.removeEventListener("seeked", update);
    };
  });

  const pct = (t: number) => (duration ? Math.min(100, Math.max(0, (t / duration) * 100)) : 0);
  /** `h:mm:ss`, with tenths when the time has them. */
  const exact = (t: number) => {
    const tenths = Math.round((t % 1) * 10) % 10;
    return tenths ? `${clock(t)}.${tenths}` : clock(t);
  };

  function seek(t: number) {
    if (video) video.currentTime = t;
  }

  function setStart(t: number) {
    start = Math.max(0, Math.min(t, end - shortest));
    seek(start);
  }

  function setEnd(t: number) {
    end = Math.min(duration, Math.max(t, start + shortest));
    seek(end);
  }

  /** A typed time, applied on Enter or on leaving the field; anything that isn't a time puts the old one back. */
  function typed(e: Event & { currentTarget: HTMLInputElement }, set: (t: number) => void, current: number) {
    const t = parseClock(e.currentTarget.value);
    if (t === null) e.currentTarget.value = exact(current);
    else set(t);
  }

  function playSegment() {
    if (!video) return;
    video.currentTime = start;
    video.play().catch(() => {});
  }

  // A playing segment stops at its end.
  $effect(() => {
    if (video && !whole && !video.paused && playhead >= end) video.pause();
  });
</script>

<div class="picker">
  <div class="slider" class:whole>
    <div class="track"></div>
    <div class="sel" style={`left: ${pct(start)}%; width: ${pct(end) - pct(start)}%`}></div>
    {#if video}<div class="head" style={`left: ${pct(playhead)}%`} title={`Playhead ${exact(playhead)}`}></div>{/if}
    <input
      type="range"
      min="0"
      max={duration}
      {step}
      value={start}
      oninput={(e) => setStart(+e.currentTarget.value)}
      aria-label="Segment start"
    />
    <input
      type="range"
      min="0"
      max={duration}
      {step}
      value={end}
      oninput={(e) => setEnd(+e.currentTarget.value)}
      aria-label="Segment end"
    />
  </div>
  <div class="ends faint small"><span>0:00</span><span>{clock(duration)}</span></div>

  <div class="row wrap controls">
    <label class="time">
      <span class="faint small">Start</span>
      <input type="text" class="mono" value={exact(start)} onchange={(e) => typed(e, setStart, start)} />
    </label>
    <label class="time">
      <span class="faint small">End</span>
      <input type="text" class="mono" value={exact(end)} onchange={(e) => typed(e, setEnd, end)} />
    </label>
    <span class="length">
      {#if whole}<b>Whole VOD</b> <span class="faint">· {clock(duration)}</span>{:else}<b>{clock(end - start)}</b>
        <span class="faint">of {clock(duration)}</span>{/if}
    </span>
    <span class="grow"></span>
    {#if video}
      <button class="small" onclick={() => setStart(playhead)} title="Segment starts where the player is">Start at playhead</button>
      <button class="small" onclick={() => setEnd(playhead)} title="Segment ends where the player is">End at playhead</button>
      {#if !whole}<button class="small" onclick={playSegment}>▶ Play segment</button>{/if}
    {/if}
    {#if !whole}
      <button
        class="ghost small"
        onclick={() => {
          start = 0;
          end = duration;
        }}>Whole VOD</button
      >
    {/if}
  </div>
</div>

<style>
  .picker {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .slider {
    position: relative;
    height: 26px;
  }
  .track,
  .sel {
    position: absolute;
    top: 10px;
    height: 6px;
    border-radius: 99px;
  }
  .track {
    left: 0;
    right: 0;
    background: var(--panel-3);
  }
  .sel {
    background: linear-gradient(90deg, var(--accent), var(--accent-2));
  }
  .whole .sel {
    opacity: 0.45;
  }
  .head {
    position: absolute;
    top: 3px;
    width: 2px;
    height: 20px;
    background: var(--text);
    transform: translateX(-1px);
    pointer-events: none;
    border-radius: 2px;
  }
  .slider input[type="range"] {
    position: absolute;
    inset: 0;
    width: 100%;
    margin: 0;
    background: none;
    appearance: none;
    -webkit-appearance: none;
    pointer-events: none;
  }
  .slider input[type="range"]::-webkit-slider-runnable-track {
    background: none;
    border: none;
  }
  .slider input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none;
    appearance: none;
    pointer-events: auto;
    width: 14px;
    height: 22px;
    margin-top: 2px;
    border-radius: 5px;
    background: var(--text);
    border: 2px solid var(--accent);
    cursor: ew-resize;
  }
  .slider input[type="range"]:focus-visible::-webkit-slider-thumb {
    outline: 2px solid var(--accent-2);
  }
  .ends {
    display: flex;
    justify-content: space-between;
  }
  .controls {
    align-items: flex-end;
  }
  .time {
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  .time input {
    width: 110px;
  }
  .length {
    padding-bottom: 6px;
  }
  .grow {
    flex: 1;
  }
  .wrap {
    flex-wrap: wrap;
  }
  .small {
    font-size: 12.5px;
  }
</style>
