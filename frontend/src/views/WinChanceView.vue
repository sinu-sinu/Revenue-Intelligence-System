<script setup lang="ts">
import { computed, reactive, ref, watch } from 'vue'
import MultiSelect from '@/components/common/MultiSelect.vue'
import Pager from '@/components/common/Pager.vue'
import RangeSlider from '@/components/common/RangeSlider.vue'
import DealList from '@/components/deals/DealList.vue'
import Notice from '@/components/layout/Notice.vue'
import PageBand from '@/components/layout/PageBand.vue'
import Reasons from '@/components/model/Reasons.vue'
import { useDeals, useModelOptions, usePrediction } from '@/composables/useDeals'
import { useFilterState } from '@/composables/useFilterState'
import type { DealFacts } from '@/api/types'
import { historyBands } from '@/describe'
import { count, errorText, percent } from '@/format'

const { data: options, error: optionsError } = useModelOptions()

// The deal being tried out
const deal = reactive({
  amount: 25000 as number | '',
  product: 'Exterior Accessories',
  region: 'Midwest',
  channel: 'Reseller',
  competitor: 'Unknown',
  client_history_band: 0,
})
const amountOk = computed(() => typeof deal.amount === 'number' && deal.amount >= 0 && deal.amount <= 1e12)
const asked = ref<DealFacts | null>({ ...deal } as DealFacts)
let timer: ReturnType<typeof setTimeout>
watch(deal, () => {
  clearTimeout(timer)
  timer = setTimeout(() => { if (amountOk.value) asked.value = { ...deal } as DealFacts }, 200)
})
const { data: prediction, error: predictionError } = usePrediction(asked)
const versusAverage = computed(() => {
  const { win_chance: chance, average } = prediction.value!
  const ratio = chance / average
  if (ratio > 0.9 && ratio < 1.1) return 'about the same as the average test deal'
  return `${chance > average ? 'above' : 'below'} the ${percent(average)} average for test deals`
})
const selects = [
  { key: 'product', label: 'Product' },
  { key: 'region', label: 'Region' },
  { key: 'channel', label: 'Sales channel' },
  { key: 'competitor', label: 'Competitor' },
] as const

// The test deals below
const PAGE_SIZE = 25
const { filters, isFiltered, reset } = useFilterState()
const offset = ref(0)
watch(filters, () => { offset.value = 0 }, { flush: 'sync' })
const { data, isLoading, error } = useDeals(computed(() => ({ ...filters, limit: PAGE_SIZE, offset: offset.value })))

function sort(column: string) {
  if (filters.sort_by === column) filters.sort_order = filters.sort_order === 'asc' ? 'desc' : 'asc'
  else Object.assign(filters, { sort_by: column, sort_order: 'desc' })
}
</script>

<template>
  <PageBand>
    <template #title>
      <span v-if="prediction" aria-live="polite">The chance of closing this deal is {{ percent(prediction.win_chance) }}</span>
      <template v-else>Win chance</template>
    </template>
    <p v-if="prediction" class="mt-3 text-band-soft">That is {{ versusAverage }}. Change the details to see what moves it.</p>
    <Notice v-if="predictionError || optionsError" role="alert" class="mt-4">{{ errorText(predictionError || optionsError) }}</Notice>

    <form v-if="options" class="mt-6 grid max-w-xl grid-cols-2 gap-x-3 gap-y-4 text-sm sm:grid-cols-3" @submit.prevent>
      <label>
        <span class="mb-1 block text-band-soft">Amount in USD</span>
        <input v-model.number="deal.amount" type="number" min="0" step="1000" class="field w-full" :aria-invalid="!amountOk" />
        <span class="mt-1 block" :class="amountOk && 'text-band-soft'">{{ amountOk ? 'Only the size range counts' : 'Enter an amount of 0 or more.' }}</span>
      </label>
      <label>
        <span class="mb-1 block text-band-soft">Past purchases</span>
        <select v-model.number="deal.client_history_band" class="field w-full">
          <option v-for="(name, band) in historyBands" :key="band" :value="band">{{ name }}</option>
        </select>
      </label>
      <label v-for="item in selects" :key="item.key">
        <span class="mb-1 block text-band-soft">{{ item.label }}</span>
        <select v-model="deal[item.key]" class="field w-full">
          <option v-for="name in options[item.key]" :key="name">{{ name }}</option>
        </select>
      </label>
    </form>

    <template v-if="prediction" #aside>
      <h2>What moves this chance</h2>
      <p class="mb-3 text-sm text-band-soft">Percentage points each fact adds or takes away</p>
      <Reasons :reasons="prediction.reasons" on-band />
    </template>
  </PageBand>

  <section class="mx-auto max-w-page px-2 pb-16 pt-8 sm:px-8" aria-labelledby="test-deals">
    <div class="px-2 sm:px-0">
      <h2 id="test-deals">Deals the model had not seen</h2>
      <p v-if="data" class="mt-1 max-w-prose text-ink-soft" aria-live="polite">
        {{ isFiltered ? `${count(data.total)} test deals match.` : `A random ${count(data.total)} of the test deals.` }}
        <template v-if="data.total">
          The model expected {{ count(Math.round(data.expected_wins)) }} wins and {{ count(data.actual_wins) }} happened.
        </template>
      </p>
    </div>
    <Notice v-if="error" role="alert" class="sheet mt-4 p-5">{{ errorText(error) }}</Notice>
    <template v-else>
      <div class="my-4 grid grid-cols-2 items-end gap-3 px-2 sm:px-0 lg:grid-cols-[repeat(4,minmax(0,1fr))_auto]">
        <MultiSelect v-model="filters.product" :options="options?.product ?? []" label="Product" placeholder="All products" />
        <MultiSelect v-model="filters.region" :options="options?.region ?? []" label="Region" placeholder="All regions" />
        <MultiSelect v-model="filters.channel" :options="options?.channel ?? []" label="Sales channel" placeholder="All channels" />
        <RangeSlider v-model:min-value="filters.min_chance" v-model:max-value="filters.max_chance" :min="0" :max="100" :step="1" label="Win chance (%)" />
        <button type="button" class="btn" :disabled="!isFiltered" @click="reset">Reset filters</button>
      </div>
      <div class="sheet pb-2">
        <DealList :deals="data?.deals ?? []" :loading="isLoading" :sort-by="filters.sort_by" :sort-order="filters.sort_order" @sort="sort" />
      </div>
      <Pager v-if="data" v-model:offset="offset" class="mt-4 px-2 sm:px-0" :limit="PAGE_SIZE" :total="data.total" />
    </template>
  </section>
</template>
