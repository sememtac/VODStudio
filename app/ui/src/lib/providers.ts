// The model providers VODStudio talks to: what each is called, where it runs by default, and which need an API key.
import type { Provider } from "./draft";

export const providers: { id: Provider; label: string; url: string }[] = [
  { id: "ollama", label: "Ollama (local)", url: "http://127.0.0.1:11434 (default)" },
  { id: "lmstudio", label: "LM Studio (local)", url: "http://127.0.0.1:1234/v1 (default)" },
  { id: "llamacpp", label: "llama.cpp server (local)", url: "http://127.0.0.1:8080/v1 (default)" },
  { id: "anthropic", label: "Claude (Anthropic API)", url: "https://api.anthropic.com (default)" },
  { id: "openai", label: "OpenAI API", url: "https://api.openai.com/v1 (default)" },
  { id: "gemini", label: "Gemini API", url: "https://generativelanguage.googleapis.com/v1beta/openai (default)" },
  { id: "custom", label: "Other provider or server", url: "https://api.example.com/v1 (required)" },
];

/** The APIs: their keys live in the OS keychain. */
export const keyed: Provider[] = ["anthropic", "openai", "gemini"];

export const envNames: Partial<Record<Provider, string>> = {
  anthropic: "ANTHROPIC_API_KEY",
  openai: "OPENAI_API_KEY",
  gemini: "GEMINI_API_KEY",
};

/** Provider `id` (Ollama for one this build doesn't know). */
export const providerOf = (id: string) => providers.find((p) => p.id === id) ?? providers[0];

/** Its name, without the note in brackets; another server goes by its address (`base`). */
export const runtimeName = (id: string, base?: string | null) => {
  if (id === "custom" && base) {
    try {
      return new URL(base).host;
    } catch {
      // Not an address yet.
    }
  }
  return providerOf(id).label.replace(/ \(.*\)$/, "");
};

/** Where it runs: `base`, or its default address. */
export const addressOf = (id: string, base: string | null | undefined) =>
  base?.trim() || providerOf(id).url.replace(/ \(.*\)$/, "");

export const needsKey = (id: string) => keyed.includes(id as Provider);
