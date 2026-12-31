<script setup lang="ts">
import { RouterLink, useRouter } from 'vue-router'
import { CheckIcon, XMarkIcon } from '@heroicons/vue/20/solid'
import DataTable from '@/components/common/DataTable.vue'
import ChanceBar from '@/components/model/ChanceBar.vue'
import type { DealSummary } from '@/api/types'
import { money } from '@/format'

defineProps<{ deals: DealSummary[]; loading?: boolean; sortBy?: string; sortOrder?: 'asc' | 'desc' }>()
defineEmits<{ sort: [column: string] }>()

const router = useRouter()
const right = 'right' as const
const columns = [
  { key: 'opportunity_id', label: 'Deal', sortable: true },
  { key: 'product', label: 'Product', sortable: true, secondary: true },
  { key: 'region', label: 'Region', sortable: true, secondary: true },
  { key: 'channel', label: 'Sales channel', sortable: true, secondary: true },
  { key: 'amount', label: 'Amount', sortable: true, secondary: true, align: right, format: (v: number) => money(v, 'USD') },
  { key: 'win_chance', label: 'Win chance', sortable: true, align: right },
  { key: 'won', label: 'What happened', sortable: true },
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
    <template #cell-opportunity_id="{ value, row }">
      <RouterLink :to="`/deals/${value}`" class="link" @click.stop>{{ value }}</RouterLink>
      <span class="block text-ink-soft md:hidden">{{ money(row.amount, 'USD') }}</span>
    </template>
    <template #cell-win_chance="{ value }"><ChanceBar :chance="value" /></template>
    <template #cell-won="{ value }">
      <span class="inline-flex items-center gap-1.5" :class="!value && 'text-ink-soft'">
        <component :is="value ? CheckIcon : XMarkIcon" class="h-4 w-4" aria-hidden="true" />{{ value ? 'Won' : 'Lost' }}
      </span>
    </template>
  </DataTable>
</template>
