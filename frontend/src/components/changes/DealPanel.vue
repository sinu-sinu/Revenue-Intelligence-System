<script setup lang="ts">
import { computed } from 'vue'
import type { ChangeReport, DealChange, DealSide } from '@/api/types'
import { day, money, shortDay, signedMoney } from '@/format'
import { periodName } from '@/periods'

const props = defineProps<{ row: DealChange; report: ChangeReport; currency: string; saving: boolean }>()
const emit = defineEmits<{ verdict: [worth: boolean | null] }>()

const show = (side: DealSide | null, read: (side: DealSide) => string) => (side ? read(side) : 'Not listed')
const facts = computed(() => {
  const { before, after } = props.row
  const rows: [string, (side: DealSide) => string][] = [
    ['Close date', (s) => day(s.projected_close)],
    ['Amount', (s) => money(s.amount, s.currency)],
    ['Stage', (s) => s.stage || 'No stage'],
    ['Outcome', (s) => s.outcome[0].toUpperCase() + s.outcome.slice(1)],
    ['Owner', (s) => s.owner || 'No owner'],
  ]
  return rows.map(([name, read]) => {
    const was = show(before, read)
    const now = show(after, read)
    return { name, was, now, changed: was !== now }
  })
})
const answer = computed(() => props.report.verdicts[props.row.opportunity_id])
const name = computed(() =>
  periodName({ start: props.report.period_start, end: props.report.period_end }),
)
</script>

<template>
  <div>
    <h3 class="break-words text-lg font-semibold">{{ row.account || row.opportunity_id }}</h3>
    <p class="text-sm text-ink-soft">{{ row.opportunity_id }}</p>

    <p v-if="row.question" class="mt-4 text-base">
      <span class="text-ink-soft">Ask {{ row.owner || 'the owner' }}</span><br />
      <span class="font-medium">{{ row.question }}</span>
    </p>

    <table class="mt-5 w-full text-sm">
      <thead>
        <tr class="border-b border-line">
          <th scope="col" class="pb-1.5"><span class="sr-only">Field</span></th>
          <th scope="col" class="pb-1.5 pr-3">{{ shortDay(report.earlier.as_of) }}</th>
          <th scope="col" class="pb-1.5">{{ shortDay(report.later.as_of) }}</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="fact in facts" :key="fact.name" class="border-b border-line align-top">
          <th scope="row" class="py-2 pr-3 font-normal">{{ fact.name }}</th>
          <td class="py-2 pr-3 text-ink-soft">{{ fact.was }}</td>
          <td class="py-2" :class="fact.changed ? 'font-semibold' : 'text-ink-soft'">{{ fact.now }}</td>
        </tr>
      </tbody>
    </table>
    <p class="mt-3 text-sm">
      {{ row.period_effect ? `${signedMoney(row.period_effect, currency)} for ${name}` : `No effect on the ${name} total` }}
    </p>

    <div class="mt-5 flex flex-wrap items-center gap-2" role="group" :aria-label="`Was ${row.account || row.opportunity_id} worth discussing?`">
      <span class="mr-1 text-sm">Worth discussing?</span>
      <button
        v-for="worth in [true, false]"
        :key="String(worth)"
        type="button"
        class="btn min-w-[3.25rem]"
        :aria-pressed="answer === worth"
        :disabled="saving"
        @click="emit('verdict', answer === worth ? null : worth)"
      >
        {{ worth ? 'Yes' : 'No' }}
      </button>
    </div>
  </div>
</template>
