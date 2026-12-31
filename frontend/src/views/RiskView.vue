<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import MultiSelect from '@/components/common/MultiSelect.vue'
import Pager from '@/components/common/Pager.vue'
import RangeSlider from '@/components/common/RangeSlider.vue'
import DealList from '@/components/deals/DealList.vue'
import Notice from '@/components/layout/Notice.vue'
import PageBand from '@/components/layout/PageBand.vue'
import { useDeals, useFilters as useFilterOptions, useSummary } from '@/composables/useDeals'
import { useFilterState } from '@/composables/useFilterState'
import { errorText, money } from '@/format'

const {
  account, salesAgent, product, riskCategory, minRiskScore, maxRiskScore, sortBy, sortOrder, filters, resetFilters,
} = useFilterState()

const PAGE_SIZE = 50
const offset = ref(0)
watch(filters, () => { offset.value = 0 }, { flush: 'sync' })
const pagedFilters = computed(() => ({ ...filters.value, limit: PAGE_SIZE, offset: offset.value }))

const { data, isLoading, error } = useDeals(pagedFilters)
const { data: options } = useFilterOptions()
const { data: summary } = useSummary()

const filtered = computed(() => !!data.value && !!summary.value && data.value.total < summary.value.total_deals)
const count = (n: number) => n.toLocaleString('en-US')

function handleSort(column: string) {
  if (sortBy.value === column) {
    sortOrder.value = sortOrder.value === 'asc' ? 'desc' : 'asc'
  } else {
    sortBy.value = column
    sortOrder.value = 'desc'
  }
}
</script>

<template>
  <PageBand>
    <template #title>Scored deals</template>
    <p v-if="data && summary" class="mt-3 max-w-prose text-band-soft" aria-live="polite">
      <template v-if="filtered">
        {{ count(data.total) }} of {{ count(summary.total_deals) }} deals match, worth {{ money(data.list_value, 'USD') }} of
        {{ money(summary.total_list_value, 'USD') }} at list price.
      </template>
      <template v-else>
        All {{ count(summary.total_deals) }} deals, worth {{ money(summary.total_list_value, 'USD') }} at list price.
        {{ count(summary.high_risk_count) }} of them score High or Critical, so the order says little about whom to call first.
      </template>
    </p>
  </PageBand>

  <div class="mx-auto max-w-page px-2 pb-16 pt-6 sm:px-8">
    <Notice v-if="error" role="alert" class="sheet p-5">{{ errorText(error) }}</Notice>
    <template v-else>
      <div class="mb-4 grid grid-cols-2 items-end gap-3 px-2 sm:px-0 lg:grid-cols-[repeat(5,minmax(0,1fr))_auto]">
        <MultiSelect v-model="riskCategory" :options="options?.risk_categories ?? []" label="Level" placeholder="All levels" />
        <MultiSelect v-model="account" :options="options?.accounts ?? []" label="Account" placeholder="All accounts" />
        <MultiSelect v-model="salesAgent" :options="options?.sales_agents ?? []" label="Owner" placeholder="All owners" />
        <MultiSelect v-model="product" :options="options?.products ?? []" label="Product" placeholder="All products" />
        <RangeSlider v-model:min-value="minRiskScore" v-model:max-value="maxRiskScore" :min="0" :max="100" :step="1" label="Score" />
        <button type="button" class="btn" :disabled="!filtered" @click="resetFilters">Reset filters</button>
      </div>
      <div class="sheet pb-2">
        <DealList :deals="data?.deals ?? []" :loading="isLoading" :sort-by="sortBy" :sort-order="sortOrder" @sort="handleSort" />
      </div>
      <Pager v-if="data" v-model:offset="offset" class="mt-4 px-2 sm:px-0" :limit="PAGE_SIZE" :total="data.total" />
    </template>
  </div>
</template>
