import type { Stage } from "./api";

/** `h:mm:ss`, or `m:ss` under an hour. */
export function clock(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = String(s % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${sec}` : `${m}:${sec}`;
}

/** `m:ss`, `h:mm:ss` or plain seconds to seconds; `null` when it isn't a time. */
export function parseClock(text: string): number | null {
  const parts = text.trim().split(":");
  if (parts.length === 0 || parts.length > 3 || parts.some((p) => p.trim() === "" || isNaN(Number(p)))) return null;
  return parts.reduce((total, p) => total * 60 + Number(p), 0);
}

export function size(bytes: number | null | undefined): string {
  if (!bytes) return "";
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;
}

export function basename(path: string): string {
  return path.split(/[\\/]/).pop() ?? path;
}

/** The folder `path` is in. */
export function parent(path: string): string {
  const i = Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\"));
  if (i <= 0) return path;
  const dir = path.slice(0, i);
  // A drive's root keeps its separator: `E:` alone is the drive's current folder.
  return /^[A-Za-z]:$/.test(dir) ? `${dir}${path[i]}` : dir;
}

export function stem(path: string): string {
  return basename(path).replace(/\.[^.]+$/, "");
}

export function extension(path: string): string {
  const name = basename(path);
  return name.includes(".") ? (name.split(".").pop() ?? "").toLowerCase() : "";
}

/** `child` shown relative to `root` when it's inside it. */
export function relative(child: string, root: string): string {
  const norm = (p: string) => p.replace(/\\/g, "/").replace(/\/+$/, "");
  const [c, r] = [norm(child), norm(root)];
  return c.toLowerCase().startsWith(r.toLowerCase() + "/") ? c.slice(r.length + 1) : c;
}

export function errorText(e: unknown): string {
  return typeof e === "string" ? e : e instanceof Error ? e.message : JSON.stringify(e);
}

/** The pipeline's stages in run order, as the app names them. */
export const stageLabels: [Stage, string][] = [
  ["probe", "Read video"],
  ["download", "Download speech model"],
  ["extract_audio", "Extract audio"],
  ["transcribe", "Transcribe"],
  ["signals", "Measure loudness"],
  ["select", "Find moments"],
  ["export", "Write timelines and lists"],
];

export const stageLabel = (stage: Stage) => stageLabels.find(([s]) => s === stage)?.[1] ?? stage;
