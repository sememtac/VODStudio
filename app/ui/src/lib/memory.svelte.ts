// The machine's memory as the header shows it: one poller for the whole app, plus what the run being set up (or
// running) needs, so the monitor can show where usage is headed.
import { api, type Memory } from "./api";

export type PhaseStage = "transcribe" | "select";

/** One phase of a run and about what it needs, in MB. */
export interface Phase {
  stage: PhaseStage;
  label: string;
  /** What it loads, in words ("large-v3-turbo on the CPU"). */
  what: string;
  ram_mb: number;
  vram_mb: number;
}

export const memory = $state<{
  reading: Memory | null;
  /** The phases of the run being set up or running. */
  plan: Phase[];
  /** Phases of the current run that are over (their memory is freed). */
  done: PhaseStage[];
  /** Whose loaded models to list. */
  provider: string;
  baseUrl: string | null;
}>({ reading: null, plan: [], done: [], provider: "ollama", baseUrl: null });

let timer: ReturnType<typeof setInterval> | undefined;
let busy = false;

/** Reads the memory now (skipped while a reading is under way or the window is hidden). */
export async function pollMemory() {
  if (busy || document.hidden) return;
  busy = true;
  try {
    memory.reading = await api.memory(memory.provider, memory.baseUrl);
  } catch {
    // The next tick tries again.
  } finally {
    busy = false;
  }
}

/** Polls every few seconds from now on. */
export function watchMemory(everyMs = 3000) {
  pollMemory();
  timer ??= setInterval(pollMemory, everyMs);
}

const MB = 1024 * 1024;

/** About what a run needs per phase; the phases don't overlap (the speech model is freed before the language model
 *  loads). whisper.cpp: its model file x1.5 for buffers and beam search, plus the audio as 16 kHz floats in RAM. A
 *  language model: its file x1.1, on the GPU as far as it fits (Ollama puts the rest in RAM). */
export function planRun(opts: {
  durationS: number;
  speech: { id: string; bytes: number; gpu: boolean } | null;
  llm: { id: string; bytes: number } | null;
  freeVramMb: number;
}): Phase[] {
  const phases: Phase[] = [];
  if (opts.speech) {
    const model = (opts.speech.bytes * 1.5) / MB + 300;
    const audio = (opts.durationS * 16000 * 4) / MB;
    const gpu = opts.speech.gpu;
    phases.push({
      stage: "transcribe",
      label: "Transcribe",
      what: `${opts.speech.id} on the ${gpu ? "GPU" : "CPU"}`,
      ram_mb: gpu ? audio : model + audio,
      vram_mb: gpu ? model : 0,
    });
  }
  if (opts.llm) {
    const total = (opts.llm.bytes * 1.1) / MB;
    const vram = Math.min(total, Math.max(0, opts.freeVramMb));
    phases.push({ stage: "select", label: "Find moments", what: opts.llm.id, ram_mb: total - vram, vram_mb: vram });
  }
  return phases;
}

export const gb = (mb: number) => `${(mb / 1024).toFixed(1)} GB`;
