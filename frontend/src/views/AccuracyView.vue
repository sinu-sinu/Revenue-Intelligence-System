<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { RouterLink } from 'vue-router'
import { ArrowLeftIcon } from '@heroicons/vue/20/solid'
import Pager from '@/components/common/Pager.vue'
import RangeSlider from '@/components/common/RangeSlider.vue'
import DealList from '@/components/deals/DealList.vue'
import Notice from '@/components/layout/Notice.vue'
import PageBand from '@/components/layout/PageBand.vue'
import { useDeals, useModel } from '@/composables/useDeals'
import { useFilterState } from '@/composables/useFilterState'
import { count, errorText, percent } from '@/format'

const { data: report, error } = useModel()

const test = computed(() => report.value?.metrics)
const rows = computed(() => test.value && [
  { name: 'This model', ...test.value.model },
  { name: `This model without “${test.value.strongest}”`, ...test.value.without_strongest },
  { name: `Win rate by “${test.value.strongest}” alone`, ...test.value.strongest_alone },
  { name: 'Always guess the average', ...test.value.average_only },
])
const drift = computed(() => {
  const { average_prediction: said, test_win_rate: real } = test.value!
  const numbers = `They average ${percent(said)}, while ${percent(real)} of the test deals closed.`
  if (Math.abs(said - real) < 0.03) return `Chances are about right on average. ${numbers}`
  return `Chances run ${said < real ? 'low' : 'high'}. ${numbers}`
})

// Past deals, next to what really happened
const PAGE_SIZE = 25
const { filters, isFiltered, reset } = useFilterState()
const offset = ref(0)
watch(filters, () => { offset.value = 0 }, { flush: 'sync' })
const { data: past, isLoading, error: pastError } = useDeals(computed(() => ({ ...filters, limit: PAGE_SIZE, offset: offset.value })))
// Another dataset may not have the column this list was sorted by.
watch(pastError, (value) => { if (value && filters.sort_by !== 'win_chance') filters.sort_by = 'win_chance' })

function sort(column: string) {
  if (filters.sort_by === column) filters.sort_order = filters.sort_order === 'asc' ? 'desc' : 'asc'
  else Object.assign(filters, { sort_by: column, sort_order: 'desc' })
}
const place = (tenth: number) => (tenth === 1 ? 'Top tenth' : tenth === 10 ? 'Bottom tenth' : `Tenth ${tenth}`)
</script>

<template>
  <PageBand>
    <template #title>
      {{ test ? `The model’s top picks closed ${percent(test.model.top_tenth_win_rate)} of the time` : 'How accurate is it?' }}
    </template>
    <template v-if="report && test">
      <p class="mt-3 max-w-prose text-band-soft">
        Among all deals it was tested on, {{ percent(test.test_win_rate) }} closed. So its high chances point to better deals, but no single
        chance is a promise.
      </p>
      <p class="mt-3 max-w-prose text-band-soft">
        It learned from {{ count(report.deals.train + report.deals.calibrate) }} closed deals ({{ report.name }}). Then it was tested on
        {{ count(report.deals.test) }} others it had not seen.
      </p>
      <RouterLink to="/deals" class="mt-5 inline-flex items-center gap-1.5 text-sm text-band-soft hover:text-band-text">
        <ArrowLeftIcon class="h-4 w-4" aria-hidden="true" />Win chance
      </RouterLink>
    </template>
    <template v-if="test" #aside>
      <h2>From the highest chances to the lowest</h2>
      <p class="mb-2 text-sm text-band-soft">The test deals, sorted by chance and split into ten equal groups.</p>
      <ul class="mb-3 mt-1 flex flex-wrap gap-x-5 gap-y-1 text-sm text-band-soft">
        <li class="flex items-center gap-2"><span class="h-3 w-5 rounded-[2px] bg-band-total" aria-hidden="true" />Really won</li>
        <li class="flex items-center gap-2"><span class="h-4 w-0.5 bg-band-text" aria-hidden="true" />Model said</li>
      </ul>
      <table class="w-full table-fixed text-sm">
        <colgroup><col class="w-28" /><col /><col class="w-14" /></colgroup>
        <thead class="sr-only"><tr><th scope="col">Rank</th><th scope="col">Predicted</th><th scope="col">Won</th></tr></thead>
        <tbody>
          <tr v-for="row in test.tenths" :key="row.tenth">
            <th scope="row" class="py-1 font-normal !text-band-soft">{{ place(row.tenth) }}</th>
            <td class="relative">
              <span class="sr-only">{{ percent(row.predicted) }}</span>
              <span class="block h-4 rounded-[2px] bg-band-total" :style="{ width: `${row.won * 100}%` }" />
              <span class="absolute top-1/2 h-6 w-0.5 -translate-y-1/2 bg-band-text ring-2 ring-band" :style="{ left: `${row.predicted * 100}%` }" />
            </td>
            <td class="text-right font-semibold">{{ percent(row.won) }}</td>
          </tr>
        </tbody>
      </table>
    </template>
  </PageBand>

  <div class="mx-auto max-w-page px-2 pb-16 pt-6 sm:px-8">
    <Notice v-if="error" role="alert" class="sheet p-5">{{ errorText(error) }}</Notice>
    <div v-else-if="report && test" class="sheet grid gap-x-14 gap-y-10 p-4 sm:p-6 lg:grid-cols-[minmax(0,6fr)_minmax(0,5fr)]">
      <section>
        <h2>Compared with simpler methods</h2>
        <div class="overflow-x-auto">
          <table class="mt-2 w-full text-sm">
            <thead>
              <tr class="border-b border-line">
                <th scope="col" class="py-2 pr-3">Method</th>
                <th scope="col" class="py-2 pr-3 text-right">Ranking score</th>
                <th scope="col" class="py-2 pr-3 text-right">Error</th>
                <th scope="col" class="py-2 text-right">Top tenth won</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(row, i) in rows" :key="row.name" class="border-b border-line" :class="i === 0 && 'font-semibold'">
                <td class="py-2 pr-3">{{ row.name }}</td>
                <td class="py-2 pr-3 text-right">{{ row.auc.toFixed(2) }}</td>
                <td class="py-2 pr-3 text-right">{{ row.brier.toFixed(3) }}</td>
                <td class="py-2 text-right">{{ percent(row.top_tenth_win_rate) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="mt-3 max-w-prose text-sm text-ink-soft">
          A ranking score (AUC) of 0.5 is guessing and 1.0 is perfect order. Error (Brier) is the average squared miss, so lower is better.
        </p>
      </section>
      <section>
        <h2>Limits</h2>
        <ul class="mt-2 text-sm">
          <li class="border-b border-line pb-2.5">
            {{ drift }}
          </li>
          <li class="border-b border-line py-2.5">It estimates whether a deal will close, not when.</li>
          <li v-if="!report.ordered_by" class="border-b border-line py-2.5">
            The file had no created date, so the test used random deals instead of the newest ones. Real accuracy is probably lower.
          </li>
          <li v-for="note in report.notes" :key="note" class="border-b border-line py-2.5">{{ note }}</li>
          <li class="border-b border-line py-2.5">
            “{{ test.strongest }}” matters most. If it was updated after deals closed, the row without it is the fairer result.
          </li>
          <li v-if="report.left_out.length" class="border-b border-line py-2.5">
            Columns it did not use: {{ report.left_out.slice(0, 12).join(', ') }}{{ report.left_out.length > 12 ? ` and ${report.left_out.length - 12} more` : '' }}.
          </li>
          <li class="py-2.5">It learned from one company’s deals and may be wrong for any other.</li>
        </ul>
      </section>
    </div>

    <section v-if="report" class="mt-10" aria-labelledby="past">
      <div class="px-2 sm:px-0">
        <h2 id="past">Check it against past deals</h2>
        <p v-if="past" class="mt-1 max-w-prose text-ink-soft" aria-live="polite">
          {{ isFiltered ? `${count(past.total)} deals match.` : `${count(past.total)} of the deals it was tested on.` }}
          <template v-if="past.total && !filters.won">
            It expected {{ count(Math.round(past.expected_wins)) }} wins and {{ count(past.actual_wins) }} happened.
          </template>
        </p>
      </div>
      <Notice v-if="pastError" role="alert" class="sheet mt-4 p-5">{{ errorText(pastError) }}</Notice>
      <template v-else>
        <div class="my-4 flex flex-wrap items-end gap-3 px-2 sm:px-0">
          <RangeSlider v-model:min-value="filters.min_chance" v-model:max-value="filters.max_chance" class="w-64" :min="0" :max="100" :step="1" label="Model said (%)" />
          <label class="text-sm">
            <span class="mb-1 block text-ink-soft">What happened</span>
            <select v-model="filters.won" class="field">
              <option value="">Won or lost</option>
              <option value="true">Won</option>
              <option value="false">Lost</option>
            </select>
          </label>
          <button type="button" class="btn" :disabled="!isFiltered" @click="reset">Reset filters</button>
        </div>
        <div class="sheet pb-2">
          <DealList :deals="past?.deals ?? []" :report="report" :loading="isLoading" :sort-by="filters.sort_by" :sort-order="filters.sort_order" @sort="sort" />
        </div>
        <Pager v-if="past" v-model:offset="offset" class="mt-4 px-2 sm:px-0" :limit="PAGE_SIZE" :total="past.total" />
      </template>
    </section>
  </div>
</template>
