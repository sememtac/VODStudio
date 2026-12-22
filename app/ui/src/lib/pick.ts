// File and folder pickers that start where their field points: at the path shown, or the nearest folder above it
// that's there.
import { open, save } from "@tauri-apps/plugin-dialog";
import { api } from "./api";

type Filter = { name: string; extensions: string[] };

const startAt = async (path: string | null | undefined) =>
  path?.trim() ? ((await api.pickerStart(path)) ?? undefined) : undefined;

/** A folder, starting at `at`. */
export async function pickFolder(title: string, at: string | null | undefined) {
  const d = await open({ multiple: false, directory: true, title, defaultPath: await startAt(at) });
  return typeof d === "string" ? d : null;
}

/** A file, starting at `at` (a file, which is selected, or a folder). */
export async function pickFile(title: string, filters: Filter[], at: string | null | undefined) {
  const f = await open({ multiple: false, directory: false, title, filters, defaultPath: await startAt(at) });
  return typeof f === "string" ? f : null;
}

/** Where to save a file, starting with `name` in folder `dir`. */
export async function pickSave(title: string, dir: string | null | undefined, name: string, filters: Filter[]) {
  const folder = await startAt(dir);
  const defaultPath = folder ? `${folder.replace(/[\\/]+$/, "")}${folder.includes("/") ? "/" : "\\"}${name}` : name;
  return (await save({ title, defaultPath, filters })) ?? null;
}
