<script lang="ts">
  import type { Snippet } from "svelte";

  let {
    title,
    hint = "",
    step = "",
    open = $bindable(true),
    collapsible = false,
    children,
    aside,
  }: {
    title: string;
    hint?: string;
    step?: string;
    open?: boolean;
    collapsible?: boolean;
    children: Snippet;
    aside?: Snippet;
  } = $props();
</script>

<section class="card">
  <header>
    {#if collapsible}
      <button class="ghost toggle" onclick={() => (open = !open)} aria-expanded={open}>
        <span class="caret" class:open>›</span>
        <h2>{title}</h2>
      </button>
    {:else}
      <div class="title">
        {#if step}<span class="step">{step}</span>{/if}
        <h2>{title}</h2>
      </div>
    {/if}
    {#if aside}<div class="aside">{@render aside()}</div>{/if}
  </header>
  {#if hint && open}<p class="hint muted">{hint}</p>{/if}
  {#if open}<div class="body">{@render children()}</div>{/if}
</section>

<style>
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .title {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .step {
    width: 22px;
    height: 22px;
    border-radius: 50%;
    display: grid;
    place-items: center;
    font-size: 12px;
    font-weight: 600;
    background: #2c2350;
    color: #b9a8ff;
  }
  .toggle {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 0;
    color: var(--text);
  }
  .toggle:hover {
    background: transparent !important;
  }
  .caret {
    display: inline-block;
    transition: transform 0.15s;
    color: var(--muted);
    font-size: 18px;
    line-height: 1;
  }
  .caret.open {
    transform: rotate(90deg);
  }
  .hint {
    margin-top: 4px;
    font-size: 13px;
  }
  .body {
    margin-top: 14px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
</style>
