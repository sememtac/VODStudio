<script lang="ts">
  import { tick } from "svelte";

  // One input per item, so each item is plainly one thing (a wrapped line in a text box reads like two). Enter adds
  // an item after the current one; Backspace in an empty one removes it.
  let {
    items = $bindable(),
    placeholder = "",
    add = "+ Add",
    columns = 1,
  }: { items: string[]; placeholder?: string; add?: string; columns?: number } = $props();

  let box = $state<HTMLDivElement | null>(null);

  async function focus(i: number) {
    await tick();
    box?.querySelectorAll("input")[i]?.focus();
  }

  function insert(at: number) {
    items.splice(at, 0, "");
    focus(at);
  }

  function onkeydown(e: KeyboardEvent, i: number) {
    if (e.key === "Enter") {
      e.preventDefault();
      insert(i + 1);
    } else if (e.key === "Backspace" && items[i] === "") {
      e.preventDefault();
      items.splice(i, 1);
      if (items.length) focus(Math.max(0, i - 1));
    }
  }
</script>

<div class="list">
  {#if items.length}
    <div class="items" style={`grid-template-columns: repeat(${columns}, minmax(0, 1fr))`} bind:this={box}>
      {#each items as _, i}
        <div class="item">
          <input type="text" bind:value={items[i]} {placeholder} onkeydown={(e) => onkeydown(e, i)} />
          <button class="ghost small" title="Remove" onclick={() => items.splice(i, 1)}>✕</button>
        </div>
      {/each}
    </div>
  {/if}
  <div>
    <button class="small" onclick={() => insert(items.length)}>{add}</button>
  </div>
</div>

<style>
  .list {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .items {
    display: grid;
    gap: 6px 10px;
  }
  .item {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .item input {
    flex: 1;
    min-width: 0;
  }
</style>
