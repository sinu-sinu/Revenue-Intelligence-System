<script setup lang="ts">
import { computed } from 'vue'
import type { DealChange } from '@/api/types'
import type { Period } from '@/periods'

/**
 * Where a deal's close date was (hollow) and is now (solid), against the end of the
 * period. The line sits at the same place in every row, so it reads down the table.
 * The same facts are written out beside it.
 */
const props = defineProps<{ row: DealChange; period: Period; reach: number }>()

function place(date: string | null | undefined) {
  if (!date) return null
  const days = (Date.parse(date) - Date.parse(props.period.end)) / 86_400_000
  const share = Math.max(-1, Math.min(1, days / props.reach))
  // Dates on the last day belong to the period, so they sit just left of the line.
  return 50 + (days <= 0 ? -3 : 0) + share * (days <= 0 ? 42 : 45)
}
const inside = (date: string | null | undefined) =>
  !!date && date >= props.period.start && date <= props.period.end

const from = computed(() => place(props.row.before?.projected_close))
const to = computed(() => place(props.row.after?.projected_close))
const moved = computed(() => from.value !== to.value)
const outcome = computed(() => props.row.after?.outcome ?? 'gone')

const tone = computed(() => {
  if (outcome.value === 'lost') return 'text-down'
  if (!moved.value || !props.row.before || !props.row.after) return 'text-ink'
  const was = inside(props.row.before.projected_close)
  const is = inside(props.row.after.projected_close)
  return was === is ? 'text-ink' : is ? 'text-up' : 'text-down'
})
</script>

<template>
  <svg class="block h-5 w-full overflow-visible" :class="tone" aria-hidden="true">
    <line v-if="from !== null && to !== null && moved" :x1="`${from}%`" :x2="`${to}%`" y1="10" y2="10" stroke="currentColor" stroke-width="2" />
    <circle v-if="from !== null && (moved || outcome === 'gone')" :cx="`${from}%`" cy="10" r="4" class="fill-paper" stroke="currentColor" stroke-width="1.5" :stroke-dasharray="outcome === 'gone' ? '2 2' : undefined" />
    <template v-if="to !== null">
      <svg v-if="outcome === 'lost'" :x="`${to}%`" y="10" class="overflow-visible">
        <path d="M-4-4 4 4M4-4-4 4" stroke="currentColor" stroke-width="2" />
      </svg>
      <svg v-else-if="outcome === 'won'" :x="`${to}%`" y="10" class="overflow-visible">
        <path d="M-5 0-1.5 4 5-4" fill="none" stroke="currentColor" stroke-width="2" />
      </svg>
      <circle v-else :cx="`${to}%`" cy="10" r="5" fill="currentColor" />
    </template>
  </svg>
</template>
