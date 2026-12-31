<script setup lang="ts">
import { ChevronDownIcon, ChevronUpIcon } from '@heroicons/vue/20/solid'

interface Column {
  key: string
  label: string
  sortable?: boolean
  align?: 'left' | 'right'
  /** Hidden on phones. */
  secondary?: boolean
  format?: (value: any, row: any) => string
}

defineProps<{
  columns: Column[]
  data: any[]
  rowKey: string
  sortBy?: string
  sortOrder?: 'asc' | 'desc'
  loading?: boolean
  empty: string
}>()

defineEmits<{ sort: [column: string]; rowClick: [row: any] }>()
</script>

<template>
  <div class="overflow-x-auto">
    <table class="w-full text-sm">
      <thead>
        <tr class="border-b border-line">
          <th
            v-for="column in columns"
            :key="column.key"
            scope="col"
            class="whitespace-nowrap px-3 py-2.5 first:pl-4 last:pr-4 sm:first:pl-6 sm:last:pr-6"
            :class="[column.align === 'right' && 'text-right', column.secondary && 'hidden md:table-cell']"
            :aria-sort="sortBy === column.key ? (sortOrder === 'asc' ? 'ascending' : 'descending') : undefined"
          >
            <button
              v-if="column.sortable"
              type="button"
              class="inline-flex items-center gap-1 hover:text-ink"
              :class="sortBy === column.key && 'font-semibold text-ink'"
              @click="$emit('sort', column.key)"
            >
              {{ column.label }}
              <component :is="sortOrder === 'asc' ? ChevronUpIcon : ChevronDownIcon" v-if="sortBy === column.key" class="h-4 w-4" aria-hidden="true" />
            </button>
            <template v-else>{{ column.label }}</template>
          </th>
        </tr>
      </thead>
      <tbody :aria-busy="loading">
        <tr v-if="loading || !data.length">
          <td :colspan="columns.length" class="px-4 py-10 text-ink-soft sm:px-6">{{ loading ? 'Loading' : empty }}</td>
        </tr>
        <tr
          v-for="row in loading ? [] : data"
          :key="row[rowKey]"
          class="cursor-pointer border-b border-line transition-colors duration-100 hover:bg-mist/60"
          @click="$emit('rowClick', row)"
        >
          <td
            v-for="column in columns"
            :key="column.key"
            class="whitespace-nowrap px-3 py-2 first:pl-4 last:pr-4 sm:first:pl-6 sm:last:pr-6"
            :class="[column.align === 'right' && 'text-right', column.secondary && 'hidden md:table-cell']"
          >
            <slot :name="`cell-${column.key}`" :value="row[column.key]" :row="row">
              {{ column.format ? column.format(row[column.key], row) : row[column.key] }}
            </slot>
          </td>
        </tr>
      </tbody>
    </table>
  </div>
</template>
