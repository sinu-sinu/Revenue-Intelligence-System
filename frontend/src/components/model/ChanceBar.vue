<script setup lang="ts">
import { percent } from '@/format'

defineProps<{ chance: number }>()
</script>

<template>
  <span class="inline-flex items-center gap-2.5">
    <span class="h-2 w-16 rounded-[2px] bg-line sm:w-24" aria-hidden="true">
      <span class="block h-full rounded-[2px] bg-ink" :style="{ width: `${chance * 100}%` }" />
    </span>
    <span class="w-[4.25rem] text-right font-semibold">{{ percent(chance) }}</span>
  </span>
</template>
