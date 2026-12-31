<script setup lang="ts">
import { computed, ref } from 'vue'
import ForecastChart from '@/components/forecast/ForecastChart.vue'
import Notice from '@/components/layout/Notice.vue'
import PageBand from '@/components/layout/PageBand.vue'
import { useForecast } from '@/composables/useForecast'
import type { ForecastRequest } from '@/api/types'
import { errorText, money } from '@/format'

const horizonWeeks = ref(12)
const request = computed<ForecastRequest>(() => ({ horizon_weeks: horizonWeeks.value, period: 'week' }))
const { data: forecast, isLoading, error } = useForecast(request)

const short = (value: number) =>
  !value ? '$0' : value >= 1e6 ? `$${(value / 1e6).toFixed(2)}M` : `$${Math.round(value / 1000).toLocaleString('en-US')}K`
const whole = (value: number) => money(Math.round(value), 'USD')
const weeks = computed(() => Math.round((forecast.value?.summary.horizon_days ?? 0) / 7))
const largest = computed(() =>
  [...(forecast.value?.deal_forecasts ?? [])].sort((a, b) => b.expected_value - a.expected_value).slice(0, 10),
)
</script>

<template>
  <PageBand>
    <template #title>
      <template v-if="forecast?.summary.total_deals">Simulated sales reach {{ short(forecast.summary.p50_forecast) }} in {{ weeks }} weeks</template>
      <template v-else>Simulated forecast</template>
    </template>
    <p v-if="forecast?.summary.total_deals" class="mt-3 max-w-prose text-band-soft">
      The middle 80% of {{ forecast.summary.simulation_runs.toLocaleString('en-US') }} runs fall between
      {{ short(forecast.summary.p10_forecast) }} and {{ short(forecast.summary.p90_forecast) }}. How often real sales land in that range is unknown.
    </p>
    <label class="mt-6 inline-block text-sm">
      <span class="mb-1 block text-band-soft">Forecast horizon</span>
      <select v-model.number="horizonWeeks" class="field">
        <option v-for="n in [4, 8, 12, 26]" :key="n" :value="n">{{ n }} weeks</option>
      </select>
    </label>
  </PageBand>

  <div class="mx-auto max-w-page space-y-6 px-2 pb-16 pt-6 sm:px-8">
    <Notice v-if="error" role="alert" class="sheet p-5">{{ errorText(error) }}</Notice>
    <p v-else-if="isLoading" class="px-2 text-ink-soft">Running the simulation</p>
    <p v-else-if="forecast && !forecast.periods.length" class="sheet p-6">There are no deals to simulate.</p>
    <template v-else-if="forecast">
      <section class="sheet grid gap-x-10 gap-y-8 p-4 sm:p-6 lg:grid-cols-[minmax(0,1fr)_22rem]">
        <div class="min-w-0">
          <h2 class="mb-3">Cumulative simulated sales</h2>
          <ForecastChart :periods="forecast.periods" />
        </div>
        <div class="max-h-[25rem] overflow-y-auto" tabindex="0" role="region" aria-label="Totals by week">
          <table class="w-full text-right text-sm">
            <thead class="sticky top-0 bg-paper">
              <tr>
                <th scope="col" class="pb-2">Week</th>
                <th scope="col" class="pb-2 text-right">Low (P10)</th>
                <th scope="col" class="pb-2 text-right">Median</th>
                <th scope="col" class="pb-2 text-right">High (P90)</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="p in forecast.periods" :key="p.period" class="border-t border-line">
                <th scope="row" class="whitespace-nowrap py-1.5 font-normal">{{ p.period }}</th>
                <td class="py-1.5 text-ink-soft">{{ short(p.p10) }}</td>
                <td class="py-1.5 font-semibold">{{ short(p.p50) }}</td>
                <td class="py-1.5 text-ink-soft">{{ short(p.p90) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section class="sheet p-4 sm:p-6">
        <h2>Largest weighted deals, any close date</h2>
        <div class="overflow-x-auto">
          <table class="mt-2 w-full text-sm" aria-label="Largest weighted deals">
            <thead>
              <tr class="border-b border-line">
                <th scope="col" class="py-2 pr-3">Account</th>
                <th scope="col" class="py-2 pr-3">Product</th>
                <th scope="col" class="py-2 pr-3 text-right">Win chance</th>
                <th scope="col" class="hidden py-2 pr-3 text-right sm:table-cell">List price</th>
                <th scope="col" class="py-2 text-right">Weighted</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="deal in largest" :key="deal.opportunity_id" class="border-b border-line">
                <td class="py-2 pr-3">
                  <RouterLink :to="`/deals/${deal.opportunity_id}`" class="link">{{ deal.account === 'Unknown' ? deal.opportunity_id : deal.account }}</RouterLink>
                </td>
                <td class="whitespace-nowrap py-2 pr-3">{{ deal.product }}</td>
                <td class="py-2 pr-3 text-right">{{ (deal.win_probability * 100).toFixed(0) }}%</td>
                <td class="hidden py-2 pr-3 text-right sm:table-cell">{{ whole(deal.product_sales_price) }}</td>
                <td class="py-2 text-right font-semibold">{{ whole(deal.expected_value) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </template>
  </div>
</template>
