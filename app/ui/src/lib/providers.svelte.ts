// The model providers VODStudio talks to, as the engine describes them (`AppInfo.providers`): what each is called,
// where it runs unless told, whether it takes a key, whether its runtime installs models.
import type { ProviderInfo } from "./api";

export const known = $state<{ list: ProviderInfo[] }>({ list: [] });

/** Provider `id`, if this build knows it. */
export const providerOf = (id: string) => known.list.find((p) => p.id === id);

/** Its name, without the note in brackets; another server goes by its address (`base`). */
export const runtimeName = (id: string, base?: string | null) => {
  const p = providerOf(id);
  if (p && !p.base_url && base) {
    try {
      return new URL(base).host;
    } catch {
      // Not an address yet.
    }
  }
  return p?.name.replace(/ \(.*\)$/, "") ?? id;
};

/** Where it runs: `base`, or its default address. */
export const addressOf = (id: string, base: string | null | undefined) => base?.trim() || providerOf(id)?.base_url || "";

/** It takes an API key wherever it runs. */
export const needsKey = (id: string) => !!providerOf(id)?.key;
