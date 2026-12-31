<script setup lang="ts">
/** The top of every page: the answer on the left, supporting detail on the right. */
defineSlots<{ title(): any; default?(): any; aside?(): any }>()
</script>

<template>
  <section class="on-band bg-band text-band-text">
    <div
      class="mx-auto grid max-w-page gap-x-14 gap-y-8 px-4 pb-10 pt-8 sm:px-8"
      :class="$slots.aside ? 'lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]' : ''"
    >
      <div class="min-w-0">
        <h1><slot name="title" /></h1>
        <slot />
      </div>
      <div v-if="$slots.aside" class="min-w-0"><slot name="aside" /></div>
    </div>
  </section>
</template>
