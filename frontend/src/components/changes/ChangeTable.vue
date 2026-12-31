<script setup lang="ts">
import { computed, ref } from 'vue'
import type { ChangeReport, DealChange } from '@/api/types'
import DateTrack from './DateTrack.vue'
import { closeDates, whatChanged } from '@/describe'
import { money, percent, shortDay, signedMoney } from '@/format'
import { periodName } from '@/periods'

const props = defineProps<{
  rows: DealChange[]
  report: ChangeReport
  currency: string
  /** Show the open deal under its row. Off when a side panel shows it. */
  inline: boolean
}>()
const selected = defineModel<string | null>({ required: true })
defineSlots<{ detail(props: { row: DealChange }): any }>()

const period = computed(() => ({ start: props.report.period_start, end: props.report.period_end }))

// Days shown either side of the period end. Far-off dates sit at the edge.
const reach = computed(() => {
  const end = Date.parse(period.value.end)
  const distances = props.rows
    .flatMap((r) => [r.before?.projected_close, r.after?.projected_close])
    .filter((d): d is string => !!d)
    .map((d) => Math.abs(Date.parse(d) - end) / 86_400_000)
  return Math.min(75, Math.max(14, ...distances))
})

const body = ref<HTMLElement>()
function step(event: KeyboardEvent, by: number) {
  const buttons = [...body.value!.querySelectorAll<HTMLButtonElement>('button[data-row]')]
  const next = buttons[buttons.indexOf(event.currentTarget as HTMLButtonElement) + by]
  if (!next) return
  event.preventDefault()
  next.focus()
  if (!props.inline) selected.value = next.dataset.row!
}
function choose(id: string) {
  selected.value = props.inline && selected.value === id ? null : id
}

const amountNow = (row: DealChange) => (row.after ?? row.before)!
function effectTone({ period_effect: effect, categories }: DealChange) {
  if (categories.includes('won')) return 'text-ink'
  return effect > 0 ? 'text-up' : effect < 0 ? 'text-down' : 'text-ink-soft'
}
</script>

<template>
  <table class="w-full table-fixed text-sm">
    <colgroup>
      <col class="w-[40%] md:w-[22%]" />
      <col class="w-[33%] md:w-[21%]" />
      <col class="hidden md:table-column md:w-[23%]" />
      <col class="hidden md:table-column" />
      <col class="hidden md:table-column md:w-[9%]" />
      <col class="w-[27%] md:w-[13%]" />
    </colgroup>
    <thead>
      <tr class="border-b border-line">
        <th scope="col" class="py-2.5 pl-4 pr-3 sm:pl-6">Account</th>
        <th scope="col" class="py-2.5 pr-3">What changed</th>
        <th scope="col" class="relative hidden md:table-cell">
          <span class="sr-only">Close date against the end of the period</span>
          <span class="grid grid-cols-2" aria-hidden="true">
            <span class="truncate pr-2 text-right">{{ periodName(period).length > 14 ? 'In period' : periodName(period) }}</span>
            <span class="truncate pl-2">After {{ shortDay(period.end) }}</span>
          </span>
          <span class="absolute bottom-0 left-1/2 top-1/4 w-px bg-ink" aria-hidden="true" />
        </th>
        <th scope="col" class="hidden py-2.5 pr-3 text-right align-top md:table-cell">Amount</th>
        <th scope="col" class="hidden py-2.5 pr-3 text-right leading-tight md:table-cell">Win chance</th>
        <th scope="col" class="py-2.5 pr-4 text-right leading-tight sm:pr-6">Effect on total</th>
      </tr>
    </thead>
    <tbody ref="body">
      <template v-for="row in rows" :key="row.opportunity_id">
        <tr
          class="cursor-pointer border-b border-line align-top transition-colors duration-100"
          :class="selected === row.opportunity_id ? 'bg-tint' : 'hover:bg-mist/60'"
          @click="choose(row.opportunity_id)"
        >
          <td class="py-2.5 pl-4 pr-3 sm:pl-6">
            <button
              type="button"
              class="block w-full break-words text-left font-semibold"
              :data-row="row.opportunity_id"
              :aria-expanded="inline ? selected === row.opportunity_id : undefined"
              :aria-pressed="inline ? undefined : selected === row.opportunity_id"
              @click.stop="choose(row.opportunity_id)"
              @keydown.down="step($event, 1)"
              @keydown.up="step($event, -1)"
            >
              {{ row.account || row.opportunity_id }}
            </button>
            <span class="block truncate text-ink-soft">{{ row.owner || 'No owner' }}</span>
          </td>
          <td class="py-2.5 pr-3">
            <span class="block">{{ whatChanged(row) }}</span>
            <span class="block text-ink-soft">{{ closeDates(row) }}</span>
            <span v-if="row.win_chance !== null" class="block md:hidden">{{ percent(row.win_chance) }} win chance</span>
          </td>
          <td class="relative hidden p-0 align-middle md:table-cell">
            <span class="absolute inset-y-0 left-1/2 w-px bg-ink" aria-hidden="true" />
            <DateTrack class="relative" :row="row" :period="period" :reach="reach" />
          </td>
          <td class="hidden py-2.5 pr-3 text-right md:table-cell">
            <span class="block">{{ money(amountNow(row).amount, amountNow(row).currency) }}</span>
            <span v-if="row.before && row.after && row.before.amount !== row.after.amount" class="block text-ink-soft">
              <span class="sr-only">was </span><s class="decoration-control">{{ money(row.before.amount, row.before.currency) }}</s>
            </span>
          </td>
          <td class="hidden py-2.5 pr-3 text-right md:table-cell">
            <template v-if="row.win_chance !== null">{{ percent(row.win_chance) }}</template>
            <span v-else class="text-ink-soft"><span aria-hidden="true">–</span><span class="sr-only">None</span></span>
          </td>
          <td class="py-2.5 pr-4 text-right font-semibold sm:pr-6" :class="effectTone(row)">
            {{ signedMoney(row.period_effect, currency) }}
            <span v-if="row.opportunity_id in report.verdicts" class="block font-normal text-ink-soft">
              {{ report.verdicts[row.opportunity_id] ? 'Discuss' : 'Skip' }}
            </span>
          </td>
        </tr>
        <tr v-if="inline && selected === row.opportunity_id" class="border-b border-line bg-tint">
          <td colspan="6" class="px-4 pb-6 pt-2 sm:px-6"><slot name="detail" :row="row" /></td>
        </tr>
      </template>
    </tbody>
  </table>
</template>
