<script lang="ts">
  // Which profile the settings below come from, and keeping changes to them: over it, as a new profile, or not.
  import { ask } from "@tauri-apps/plugin-dialog";
  import { onMount } from "svelte";
  import { api, type Profile, type ProfileEntry, type ProfileList } from "../lib/api";
  import { errorText } from "../lib/format";
  import { changed, copy, type Draft } from "../lib/settings";

  let { draft = $bindable(), folder }: { draft: Draft; folder: string } = $props();

  let list = $state<ProfileList<Profile>>({ profiles: [], problems: [] });
  let loaded = $state(false);
  let error = $state("");
  /** Naming a profile to create: from VODStudio's default settings ("new"), or from these ("copy"). */
  let naming = $state<"new" | "copy" | null>(null);
  let newName = $state("");

  const entry = $derived(list.profiles.find((e) => e.id === draft.profileId) ?? null);
  const edited = $derived(loaded && (!entry || changed(draft.profile, entry.profile)));
  const shipped = $derived(list.profiles.filter((e) => e.shipped));
  const own = $derived(list.profiles.filter((e) => !e.shipped));

  async function reload() {
    try {
      list = await api.profiles();
      loaded = true;
    } catch (e) {
      error = errorText(e);
    }
  }
  onMount(reload);

  function use(e: ProfileEntry<Profile>) {
    draft.profileId = e.id;
    draft.profile = copy(e.profile);
  }

  /** Whether unsaved changes may go: asked only when there are some. */
  async function mayDiscard(title: string) {
    const name = draft.profile.name || "these settings";
    return !edited || (await ask(`Discard unsaved changes to ${name}?`, { title, kind: "warning" }));
  }

  async function pick(select: HTMLSelectElement) {
    const next = list.profiles.find((e) => e.id === select.value);
    if (!next) return;
    if (!(await mayDiscard("Switch profile"))) {
      select.value = draft.profileId ?? "";
      return;
    }
    use(next);
  }

  /** A new profile: VODStudio's default settings, with this machine's model, server and speech model kept. */
  async function create() {
    if (!(await mayDiscard("New profile"))) return;
    error = "";
    try {
      const base = await api.defaultProfile();
      const now = $state.snapshot(draft.profile);
      const profile = {
        ...base,
        name: newName.trim(),
        model: now.model,
        base_url: now.base_url,
        speech: { ...base.speech, model: now.speech.model, use_gpu: now.speech.use_gpu },
      };
      const id = await api.saveProfile(null, profile);
      await reload();
      const saved = list.profiles.find((e) => e.id === id);
      if (saved) use(saved);
      naming = null;
    } catch (e) {
      error = errorText(e);
    }
  }

  async function save(asNew: boolean) {
    error = "";
    const profile = $state.snapshot(draft.profile);
    if (asNew) profile.name = newName.trim();
    try {
      const id = await api.saveProfile(asNew ? null : draft.profileId, profile);
      await reload();
      const saved = list.profiles.find((e) => e.id === id);
      if (saved) use(saved);
      naming = null;
    } catch (e) {
      error = errorText(e);
    }
  }

  async function remove() {
    const gone = entry;
    if (!gone?.saved) return;
    const what = gone.shipped ? `your changes to ${gone.profile.name}` : `profile ${gone.profile.name}`;
    if (!(await ask(`Delete ${what}?`, { title: "Delete profile", kind: "warning" }))) return;
    error = "";
    try {
      await api.deleteProfile(gone.id);
      await reload();
      // A shipped profile is back as VODStudio has it; after one of the user's own, the default.
      use(list.profiles.find((e) => e.id === gone.id) ?? list.profiles.find((e) => e.id === "default") ?? list.profiles[0]);
    } catch (e) {
      error = errorText(e);
    }
  }

  function startNaming(kind: "new" | "copy") {
    newName = kind === "new" ? "" : draft.profileId ? `${draft.profile.name} (copy)` : draft.profile.name;
    naming = kind;
  }
</script>

<div class="profile">
  <div class="row wrap">
    <label class="field grow">
      <span>Profile <span class="faint">· saved settings: what to find, model, transcript and outputs</span></span>
      <!-- Rendered with its options, so it opens on this draft's profile. -->
      {#if loaded}<select value={draft.profileId ?? ""} onchange={(e) => pick(e.currentTarget)}>
        {#if !draft.profileId}<option value="">{draft.profile.name || "Untitled"} (not saved)</option>{/if}
        <optgroup label="VODStudio's">
          {#each shipped as e}<option value={e.id}>{e.profile.name}{e.saved ? " (changed)" : ""}</option>{/each}
        </optgroup>
        {#if own.length}
          <optgroup label="Yours">
            {#each own as e}<option value={e.id}>{e.profile.name}</option>{/each}
          </optgroup>
        {/if}
      </select>{:else}<select disabled><option>Loading profiles…</option></select>{/if}
    </label>
    <div class="field">
      <span>{#if edited}<span class="warn-text">Unsaved changes</span>{:else}&nbsp;{/if}</span>
      <div class="row">
        <button
          onclick={() => startNaming("new")}
          title="VODStudio's default settings; model, server and speech model stay as they are"
        >New…</button>
        <button onclick={() => save(false)} disabled={!edited || !draft.profileId} title="Over this profile">Save</button>
        <button onclick={() => startNaming("copy")} title="These settings, under a new name">Save as new…</button>
        <button class="ghost" onclick={() => entry && use(entry)} disabled={!edited || !entry}>Discard changes</button>
        {#if entry?.saved}
          <button class="ghost" onclick={remove}>{entry.shipped ? "Reset to VODStudio's" : "Delete"}</button>
        {/if}
      </div>
    </div>
  </div>
  {#if naming}
    <div class="row">
      <input type="text" bind:value={newName} placeholder="Profile name, e.g. My stream" class="grow" />
      {#if naming === "new"}
        <button class="primary" onclick={create} disabled={!newName.trim()}>Create</button>
      {:else}
        <button class="primary" onclick={() => save(true)} disabled={!newName.trim()}>Save</button>
      {/if}
      <button class="ghost" onclick={() => (naming = null)}>Cancel</button>
    </div>
  {/if}
  {#if error}<span class="small danger-text">{error}</span>{/if}
  {#each list.problems as p}<span class="small warn-text">Couldn't read {p}</span>{/each}
  <span class="faint small">Profiles are TOML files in <span class="mono">{folder}</span>; CLI uses them too (--profile).</span>
</div>

<style>
  /* Not `.bar`: that's the global progress bar (6 px high, clipped). */
  .profile {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .wrap {
    flex-wrap: wrap;
  }
  .grow {
    flex: 1;
  }
  .small {
    font-size: 12.5px;
  }
  .warn-text {
    color: var(--warn);
  }
  .danger-text {
    color: var(--danger);
  }
</style>
