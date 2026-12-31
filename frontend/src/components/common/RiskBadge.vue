<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{ category: 'Low' | 'Medium' | 'High' | 'Critical' }>()
const levels = ['Low', 'Medium', 'High', 'Critical']
const level = computed(() => levels.indexOf(props.category) + 1)
</script>

<template>
  <!-- Rank shown by count, because color is kept for things that moved. -->
  <span class="inline-flex items-center gap-2">
    <span class="flex gap-0.5" aria-hidden="true">
      <span v-for="n in 4" :key="n" class="h-3 w-1 rounded-[1px]" :class="n <= level ? 'bg-ink' : 'bg-line'" />
    </span>
    {{ category }}
  </span>
</template>
