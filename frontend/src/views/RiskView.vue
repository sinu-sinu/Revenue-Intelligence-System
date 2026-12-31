<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import MultiSelect from '@/components/common/MultiSelect.vue'
import Pager from '@/components/common/Pager.vue'
import RangeSlider from '@/components/common/RangeSlider.vue'
import DealList from '@/components/deals/DealList.vue'
import { useDeals, useFilters as useFilterOptions, useSummary } from '@/composables/useDeals'
import { useFilterState } from '@/composables/useFilterState'
import { errorText, money } from '@/format'
import {
  ArrowPathIcon,
  AdjustmentsHorizontalIcon,
} from '@heroicons/vue/24/solid'

const {
  account,
  salesAgent,
  product,
  riskCategory,
  minRiskScore,
  maxRiskScore,
  sortBy,
  sortOrder,
  filters,
  resetFilters,
} = useFilterState()

const PAGE_SIZE = 50
const offset = ref(0)
watch(filters, () => { offset.value = 0 }, { flush: 'sync' })
const pagedFilters = computed(() => ({ ...filters.value, limit: PAGE_SIZE, offset: offset.value }))

const { data: dealsData, isLoading: dealsLoading, error } = useDeals(pagedFilters)
const { data: filterOptions } = useFilterOptions()
const { data: summary } = useSummary()

const deals = computed(() => dealsData.value?.deals ?? [])

const riskCategories = computed(() => filterOptions.value?.risk_categories ?? [])
const accounts = computed(() => filterOptions.value?.accounts ?? [])
const salesAgents = computed(() => filterOptions.value?.sales_agents ?? [])
const products = computed(() => filterOptions.value?.products ?? [])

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
  <div class="space-y-6">
    <!-- Header -->
    <div class="flex items-center justify-between">
      <div>
        <h1 class="text-3xl font-semibold text-surface-50 tracking-tight">Scored deals</h1>
        <p class="mt-2 text-surface-400">Rule-based scores on list prices. Nearly every deal scores High or Critical, so this is not a work queue.</p>
      </div>
      <button
        @click="resetFilters"
        class="inline-flex items-center gap-2 px-4 py-2.5 bg-surface-800 hover:bg-surface-700 text-surface-200 rounded-xl border border-surface-700 transition-all text-sm font-medium"
      >
        <ArrowPathIcon class="w-4 h-4" />
        Reset filters
      </button>
    </div>

    <!-- Filtered and whole-pipeline totals -->
    <dl v-if="dealsData && summary" class="grid grid-cols-1 sm:grid-cols-2 gap-4">
      <div class="card-dark p-4">
        <dt class="text-sm text-surface-400">Matching the filters</dt>
        <dd class="mt-1 text-xl font-semibold tabular-nums text-surface-50">
          {{ dealsData.total.toLocaleString('en-US') }} deals, {{ money(dealsData.list_value, 'USD') }}
        </dd>
      </div>
      <div class="card-dark p-4">
        <dt class="text-sm text-surface-400">Whole sample pipeline</dt>
        <dd class="mt-1 text-xl font-semibold tabular-nums text-surface-50">
          {{ summary.total_deals.toLocaleString('en-US') }} deals, {{ money(summary.total_list_value, 'USD') }}
        </dd>
      </div>
    </dl>
    <p v-if="error" role="alert" class="card-dark p-4 text-amber-200">{{ errorText(error) }}</p>

    <!-- Filters -->
    <div class="bg-surface-900 border border-surface-800 rounded-2xl shadow-card p-6 relative z-20" style="overflow: visible;">
      <div class="flex items-center gap-3 mb-5">
        <AdjustmentsHorizontalIcon class="w-5 h-5 text-accent-500" />
        <h3 class="text-sm font-semibold text-surface-200">Filters</h3>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-5">
        <!-- Risk Category -->
        <MultiSelect
          v-model="riskCategory"
          :options="riskCategories"
          label="Risk Level"
          placeholder="All levels"
        />

        <!-- Account -->
        <MultiSelect
          v-model="account"
          :options="accounts"
          label="Account"
          placeholder="All accounts"
        />

        <!-- Sales Rep -->
        <MultiSelect
          v-model="salesAgent"
          :options="salesAgents"
          label="Sales Rep"
          placeholder="All reps"
        />

        <!-- Product -->
        <MultiSelect
          v-model="product"
          :options="products"
          label="Product"
          placeholder="All products"
        />

        <!-- Risk Score Range -->
        <RangeSlider
          v-model:minValue="minRiskScore"
          v-model:maxValue="maxRiskScore"
          :min="0"
          :max="100"
          :step="1"
          label="Risk Score Range"
        />
      </div>
    </div>

    <!-- Deal Table -->
    <div v-if="!error" class="relative z-10 space-y-4">
      <DealList
        :deals="deals"
        :loading="dealsLoading"
        :sort-by="sortBy"
        :sort-order="sortOrder"
        @sort="handleSort"
      />
      <Pager v-if="dealsData" v-model:offset="offset" :limit="PAGE_SIZE" :total="dealsData.total" />
    </div>
  </div>
</template>
