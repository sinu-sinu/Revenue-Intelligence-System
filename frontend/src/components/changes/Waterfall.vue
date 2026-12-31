<script setup lang="ts">
import { computed } from 'vue'
import { categoryLabels, type ChangeCategory, type CurrencyChanges } from '@/api/types'
import { day, money, signedMoney } from '@/format'

const props = defineProps<{ report: CurrencyChanges; from: string; to: string }>()
/** The change type the deal list is filtered to. */
const selected = defineModel<ChangeCategory | null>({ required: true })

const steps = computed(() => {
  let balance = props.report.opening
  return props.report.bridge.map((row) => {
    const start = balance
    balance += row.net
    return { ...row, low: Math.min(start, balance), high: Math.max(start, balance), end: balance }
  })
})
const scale = computed(() =>
  Math.max(props.report.opening, props.report.closing, ...steps.value.map((s) => s.high), 1),
)
// Won deals leave the open pipeline, but that is not a loss, so they stay neutral.
const tone = (step: { category: ChangeCategory; net: number }) =>
  step.category === 'won' ? 'bg-band-total' : step.net > 0 ? 'bg-up-band' : step.net < 0 ? 'bg-down-band' : 'bg-band-line'
const percent = (value: number) => `${(value / scale.value) * 100}%`
const row = '-mx-2 grid w-[calc(100%+1rem)] rounded-control px-2 grid-cols-[8.5rem_minmax(0,1fr)_5.5rem] items-center gap-3 sm:grid-cols-[11rem_minmax(0,1fr)_6.5rem]'
</script>

<template>
  <div class="text-sm">
    <div :class="row" class="h-8">
      <span>{{ day(from) }}</span>
      <span class="relative h-4"><span class="bar bg-band-total" :style="{ left: 0, width: percent(report.opening) }" /></span>
      <span class="text-right font-semibold">{{ money(report.opening, report.currency) }}</span>
    </div>

    <ul aria-label="Changes to open pipeline">
      <li v-for="step in steps" :key="step.category">
        <button
          type="button"
          :class="[row, selected === step.category ? 'bg-band-raised' : 'hover:bg-band-raised/60']"
          class="h-8 text-left transition-colors duration-100"
          :aria-pressed="selected === step.category"
          :title="`Show only these deals: ${categoryLabels[step.category].toLowerCase()}`"
          @click="selected = selected === step.category ? null : step.category"
        >
          <span class="flex justify-between gap-2 text-band-soft" :class="selected === step.category && '!text-band-text'">
            <span class="truncate">{{ categoryLabels[step.category] }}</span>
            <span><span class="sr-only">, </span>{{ step.deals }}<span class="sr-only"> deals</span></span>
          </span>
          <span class="relative h-full">
            <!-- Carries the running balance from one row to the next. -->
            <span class="absolute bottom-0 top-1/2 w-px bg-band-line" :style="{ left: percent(step.end) }" />
            <span
              class="bar top-1/2 h-4 -translate-y-1/2"
              :class="tone(step)"
              :style="{ left: percent(step.low), width: percent(step.high - step.low) }"
            />
          </span>
          <span class="text-right">{{ signedMoney(step.net, report.currency) }}</span>
        </button>
      </li>
    </ul>

    <div :class="row" class="h-8">
      <span>{{ day(to) }}</span>
      <span class="relative h-4"><span class="bar bg-band-total" :style="{ left: 0, width: percent(report.closing) }" /></span>
      <span class="text-right font-semibold">{{ money(report.closing, report.currency) }}</span>
    </div>
  </div>
</template>

<style scoped>
/* Bars slide to their new place when the exports or period change. */
.bar {
  position: absolute;
  height: 1rem;
  min-width: 2px;
  border-radius: 2px;
  transition: left 260ms ease-out, width 260ms ease-out;
}
</style>
