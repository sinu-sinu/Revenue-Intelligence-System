<script setup lang="ts">
import { computed } from 'vue'
import Notice from '@/components/layout/Notice.vue'
import PageBand from '@/components/layout/PageBand.vue'
import { useModel } from '@/composables/useDeals'
import { count, errorText, percent } from '@/format'

const { data: report, error } = useModel()

const rows = computed(() => report.value && [
  { name: 'This model', ...report.value.model },
  { name: 'This model without past purchases', ...report.value.without_past_purchases },
  ...Object.entries(report.value.baselines).map(([name, score]) => ({ name, ...score })),
])
const place = (tenth: number) => (tenth === 1 ? 'Top tenth' : tenth === 10 ? 'Bottom tenth' : `Tenth ${tenth}`)
</script>

<template>
  <PageBand>
    <template #title>
      {{ report ? `The model’s top picks closed ${percent(report.model.top_tenth_win_rate)} of the time` : 'Model test' }}
    </template>
    <template v-if="report">
      <p class="mt-3 max-w-prose text-band-soft">
        Across all {{ count(report.deals.test) }} test deals, {{ percent(report.test_win_rate) }} closed. The model learned from
        {{ count(report.deals.train + report.deals.calibrate) }} other deals and saw none of these.
      </p>
    </template>
    <template v-if="report" #aside>
      <h2>Win rate by predicted rank</h2>
      <ul class="mb-3 mt-1 flex flex-wrap gap-x-5 gap-y-1 text-sm text-band-soft">
        <li class="flex items-center gap-2"><span class="h-3 w-5 rounded-[2px] bg-band-total" aria-hidden="true" />Won</li>
        <li class="flex items-center gap-2"><span class="h-4 w-0.5 bg-band-text" aria-hidden="true" />Model predicted</li>
      </ul>
      <table class="w-full table-fixed text-sm">
        <colgroup><col class="w-28" /><col /><col class="w-14" /></colgroup>
        <thead class="sr-only"><tr><th scope="col">Rank</th><th scope="col">Predicted</th><th scope="col">Won</th></tr></thead>
        <tbody>
          <tr v-for="row in report.tenths" :key="row.tenth">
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
    <div v-else-if="report" class="sheet grid gap-x-14 gap-y-10 p-4 sm:p-6 lg:grid-cols-[minmax(0,6fr)_minmax(0,5fr)]">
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
            Predictions run low. They average {{ percent(report.average_prediction) }}, while {{ percent(report.test_win_rate) }} of the test deals closed.
          </li>
          <li class="border-b border-line py-2.5">The data has no dates, so the model cannot say when a deal will close. Test deals are the ones with the highest deal numbers.</li>
          <li class="border-b border-line py-2.5">
            The model reads a deal’s size range, not its exact amount. Exact figures won far more often than round ones, probably because amounts were corrected after a win.
          </li>
          <li class="border-b border-line py-2.5">
            Past purchases matter most. If that figure was updated after deals closed, the row without it is the fairer result.
          </li>
          <li class="border-b border-line py-2.5">
            The {{ report.left_out.length }} columns about time and stage changes were left out, because they are only known once a deal has moved or closed.
          </li>
          <li class="py-2.5">It learned from one company’s deals. Another company needs its own closed deals to train on.</li>
        </ul>
      </section>
    </div>
  </div>
</template>
