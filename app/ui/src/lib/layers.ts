// The layers a model can serve (hear, see, decide), from what its runtime or the library says it can do: one list of
// words (`vision`, `audio`, `thinking`, `tools`), shown the same way wherever a model is listed.

/** A layer a model can serve, as it is shown on the model. */
export interface Layer {
  label: string;
  /** What it means, on hover. */
  title: string;
  /** The model can do it, but VODStudio doesn't use it for that layer. */
  unused?: boolean;
}

/** The layers a model can serve, from what it can do (`can`; null: its runtime can't say). Every language model can
 *  decide, so that goes unsaid: a mark on every model would tell nothing. Speech models aren't language models: they
 *  hear, and say nothing here. Thinking and tools aren't layers: the CLI lists them. */
export function layers(can: string[] | null | undefined): Layer[] {
  const shown: Layer[] = [];
  if (can?.includes("vision")) {
    // "Vision support", as Setup's notice and Settings' test say it.
    shown.push({ label: "vision", title: "Has vision support: can be vision model" });
  }
  if (can?.includes("audio")) {
    shown.push({
      label: "audio",
      title: "Takes audio, but isn't used to hear: hearing needs a speech model, which times every word",
      unused: true,
    });
  }
  return shown;
}
