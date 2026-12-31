<script setup lang="ts">
import { computed } from 'vue'
import { RouterLink, useRouter } from 'vue-router'
import { CheckIcon, XMarkIcon } from '@heroicons/vue/20/solid'
import DataTable from '@/components/common/DataTable.vue'
import ChanceBar from '@/components/model/ChanceBar.vue'
import type { DealSummary, ModelReport } from '@/api/types'
import { money } from '@/format'

const props = defineProps<{ deals: DealSummary[]; report: ModelReport; loading?: boolean; sortBy?: string; sortOrder?: 'asc' | 'desc' }>()
defineEmits<{ sort: [column: string] }>()

const router = useRouter()
const page = (id: string) => `/accuracy/${encodeURIComponent(id)}`
const right = 'right' as const
const hasAmount = computed(() => props.report.fields.some((f) => f.key === 'amount'))
const amount = (deal: DealSummary) => money(deal.facts.amount as number | null, props.report.currency)
const columns = computed(() => [
  { key: 'opportunity_id', label: 'Deal', sortable: true },
  // Three facts are enough to recognize a deal. Its own page has the rest.
  ...props.report.fields.filter((f) => f.type === 'choice').slice(0, 3).map((f) => ({
    key: f.key, label: f.label, sortable: true, secondary: true,
    format: (_: unknown, row: DealSummary) => String(row.facts[f.key] || 'Blank'),
  })),
  ...(hasAmount.value ? [{
    key: 'amount', label: 'Amount', sortable: true, secondary: true, align: right,
    format: (_: unknown, row: DealSummary) => amount(row),
  }] : []),
  { key: 'win_chance', label: 'Model said', sortable: true, align: right },
  { key: 'won', label: 'What happened', sortable: true },
])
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
    @row-click="router.push(page($event.opportunity_id))"
  >
    <template #cell-opportunity_id="{ value, row }">
      <RouterLink :to="page(value)" class="link" @click.stop>{{ value }}</RouterLink>
      <span v-if="hasAmount" class="block text-ink-soft md:hidden">{{ amount(row) }}</span>
    </template>
    <template #cell-win_chance="{ value }"><ChanceBar :chance="value" /></template>
    <template #cell-won="{ value }">
      <span class="inline-flex items-center gap-1.5" :class="!value && 'text-ink-soft'">
        <component :is="value ? CheckIcon : XMarkIcon" class="h-4 w-4" aria-hidden="true" />{{ value ? 'Won' : 'Lost' }}
      </span>
    </template>
  </DataTable>
</template>
