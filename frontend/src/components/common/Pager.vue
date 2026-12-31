<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{ offset: number; limit: number; total: number }>()
const emit = defineEmits<{ 'update:offset': [value: number] }>()

const first = computed(() => (props.total ? props.offset + 1 : 0))
const last = computed(() => Math.min(props.offset + props.limit, props.total))
</script>

<template>
  <nav aria-label="Pages" class="flex flex-wrap items-center justify-between gap-3 text-sm">
    <p aria-live="polite">
      {{ first.toLocaleString('en-US') }} to {{ last.toLocaleString('en-US') }} of {{ total.toLocaleString('en-US') }}
    </p>
    <div class="flex gap-2">
      <button type="button" class="btn" :disabled="offset === 0" @click="emit('update:offset', Math.max(0, offset - limit))">Previous</button>
      <button type="button" class="btn" :disabled="last >= total" @click="emit('update:offset', offset + limit)">Next</button>
    </div>
  </nav>
</template>
