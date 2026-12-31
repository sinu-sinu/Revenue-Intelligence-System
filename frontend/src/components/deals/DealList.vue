<script setup lang="ts">
import { RouterLink, useRouter } from 'vue-router'
import DataTable from '@/components/common/DataTable.vue'
import RiskBadge from '@/components/common/RiskBadge.vue'
import type { DealSummary } from '@/api/types'
import { money } from '@/format'

defineProps<{ deals: DealSummary[]; loading?: boolean; sortBy?: string; sortOrder?: 'asc' | 'desc' }>()
defineEmits<{ sort: [column: string] }>()

const router = useRouter()
const right = 'right' as const
const columns = [
  { key: 'account', label: 'Account', sortable: true },
  { key: 'opportunity_id', label: 'Deal', sortable: true, secondary: true },
  { key: 'sales_agent', label: 'Owner', sortable: true, secondary: true },
  { key: 'product', label: 'Product', sortable: true, secondary: true },
  { key: 'risk_score', label: 'Score', sortable: true, align: right },
  { key: 'risk_category', label: 'Level' },
  { key: 'win_probability', label: 'Win chance', sortable: true, secondary: true, align: right, format: (v: number) => `${(v * 100).toFixed(0)}%` },
  { key: 'product_sales_price', label: 'List price', sortable: true, align: right, format: (v: number) => money(v, 'USD') },
]
</script>

<template>
  <DataTable
    :columns="columns"
    :data="deals"
    row-key="opportunity_id"
    :loading="loading"
    :sort-by="sortBy"
    :sort-order="sortOrder"
    empty="No deals match these filters."
    @sort="$emit('sort', $event)"
    @row-click="router.push(`/deals/${$event.opportunity_id}`)"
  >
    <template #cell-account="{ value, row }">
      <span :class="value === 'Unknown' ? 'text-ink-soft' : 'font-semibold'">{{ value === 'Unknown' ? 'No account' : value }}</span>
      <RouterLink :to="`/deals/${row.opportunity_id}`" class="link block w-fit md:hidden" @click.stop>{{ row.opportunity_id }}</RouterLink>
    </template>
    <template #cell-opportunity_id="{ value }">
      <RouterLink :to="`/deals/${value}`" class="link" @click.stop>{{ value }}</RouterLink>
    </template>
    <template #cell-risk_category="{ value }"><RiskBadge :category="value" /></template>
  </DataTable>
</template>
