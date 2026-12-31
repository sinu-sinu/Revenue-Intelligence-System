<script setup lang="ts">
import { computed } from 'vue'
import type { Reason } from '@/api/types'
import { factValue } from '@/describe'

const props = defineProps<{ reasons: Reason[]; onBand?: boolean }>()

const scale = computed(() => Math.max(10, ...props.reasons.map((r) => Math.abs(r.points))))
const width = (points: number) => `${(Math.abs(points) / scale.value) * 50}%`
const points = (value: number) => {
  const whole = Math.round(value)
  return whole ? `${whole > 0 ? '+' : '−'}${Math.abs(whole)}` : '0'
}
const color = (value: number) =>
  props.onBand ? (value > 0 ? 'bg-up-band' : 'bg-down-band') : value > 0 ? 'bg-up' : 'bg-down'
</script>

<template>
  <table class="w-full table-fixed text-sm">
    <colgroup><col class="w-[42%]" /><col /><col class="w-16" /></colgroup>
    <thead class="sr-only">
      <tr><th scope="col">Fact</th><th scope="col">Direction</th><th scope="col">Percentage points</th></tr>
    </thead>
    <tbody>
      <tr v-for="reason in reasons" :key="reason.feature">
        <th scope="row" class="py-1.5 pr-3 font-normal" :class="onBand && '!text-band-soft'">
          {{ reason.label }}
          <span class="block truncate" :class="onBand ? 'text-band-text' : 'text-ink'">{{ factValue(reason.feature, reason.value) }}</span>
        </th>
        <td class="relative" aria-hidden="true">
          <span class="absolute inset-y-0 left-1/2 w-px" :class="onBand ? 'bg-band-line' : 'bg-ink'" />
          <span
            class="absolute top-1/2 h-4 -translate-y-1/2 rounded-[2px] transition-[width] duration-200 ease-out"
            :class="color(reason.points)"
            :style="{ width: width(reason.points), [reason.points > 0 ? 'left' : 'right']: '50%' }"
          />
        </td>
        <td class="text-right font-semibold">{{ points(reason.points) }}</td>
      </tr>
    </tbody>
  </table>
</template>
