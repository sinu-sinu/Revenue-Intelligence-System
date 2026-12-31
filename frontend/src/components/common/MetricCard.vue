<script setup lang="ts">
/** One labeled fact. Use inside a <dl>. */
defineProps<{ label: string; value: string; note?: string }>()
</script>

<template>
  <div>
    <dt class="text-sm text-ink-soft">{{ label }}</dt>
    <dd class="mt-0.5 text-lg font-semibold">{{ value }}</dd>
    <dd v-if="note" class="text-sm text-ink-soft">{{ note }}</dd>
  </div>
</template>
