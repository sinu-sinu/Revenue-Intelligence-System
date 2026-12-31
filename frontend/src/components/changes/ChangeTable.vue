<script setup lang="ts">
import { ref, watch } from 'vue'
import { ChevronDownIcon, ChevronRightIcon } from '@heroicons/vue/24/solid'
import { categoryLabels, type DealChange } from '@/api/types'
import { day, money, signedMoney } from '@/format'

const props = defineProps<{
  rows: DealChange[]
  currency: string
  verdicts: Record<string, boolean>
  saving: boolean
}>()

const emit = defineEmits<{ verdict: [id: string, worth: boolean | null] }>()

const openId = ref<string | null>(null)
watch(() => props.rows, () => { openId.value = null })

function toggle(id: string) {
  openId.value = openId.value === id ? null : id
}

function label(row: DealChange) {
  return row.categories.map((c) => categoryLabels[c]).join(', ') || 'No change'
}

// Red is for a confirmed loss. Amber is for anything still needing an answer.
function tone(row: DealChange) {
  if (row.categories.includes('lost')) return 'text-rose-300'
  if (row.question) return 'text-amber-300'
  return 'text-surface-300'
}

function answer(id: string, worth: boolean) {
  emit('verdict', id, props.verdicts[id] === worth ? null : worth)
}
</script>

<template>
  <div class="overflow-x-auto border border-surface-800 rounded-lg">
    <table class="w-full text-sm">
      <thead class="bg-surface-900 text-left text-surface-400">
        <tr>
          <th scope="col" class="px-3 py-2 font-medium">Account</th>
          <th scope="col" class="px-3 py-2 font-medium hidden md:table-cell">Owner</th>
          <th scope="col" class="px-3 py-2 font-medium">Change</th>
          <th scope="col" class="px-3 py-2 font-medium hidden lg:table-cell">Projected close</th>
          <th scope="col" class="px-3 py-2 font-medium text-right hidden lg:table-cell">Amount</th>
          <th scope="col" class="px-3 py-2 font-medium text-right">Effect on period</th>
        </tr>
      </thead>
      <tbody>
        <template v-for="row in rows" :key="row.opportunity_id">
          <tr
            class="border-t border-surface-800 align-top cursor-pointer"
            :class="openId === row.opportunity_id ? 'bg-accent-500/10' : 'hover:bg-surface-900'"
            @click="toggle(row.opportunity_id)"
          >
            <td class="px-3 py-2.5 min-w-[9rem] max-w-[18rem]">
              <button
                type="button"
                class="flex items-start gap-1.5 text-left font-medium text-surface-50"
                :aria-expanded="openId === row.opportunity_id"
                :aria-controls="`detail-${row.opportunity_id}`"
                @click.stop="toggle(row.opportunity_id)"
              >
                <component
                  :is="openId === row.opportunity_id ? ChevronDownIcon : ChevronRightIcon"
                  class="w-4 h-4 mt-0.5 flex-shrink-0 text-surface-400"
                  aria-hidden="true"
                />
                <span class="break-words min-w-0">{{ row.account || row.opportunity_id }}</span>
              </button>
              <span class="md:hidden block pl-[1.375rem] text-surface-400">{{ row.owner || 'No owner' }}</span>
              <span v-if="row.opportunity_id in verdicts" class="block pl-[1.375rem] text-surface-400">
                {{ verdicts[row.opportunity_id] ? 'Worth discussing' : 'Not worth discussing' }}
              </span>
            </td>
            <td class="px-3 py-2.5 hidden md:table-cell">{{ row.owner || 'No owner' }}</td>
            <td class="px-3 py-2.5" :class="tone(row)">{{ label(row) }}</td>
            <td class="px-3 py-2.5 hidden lg:table-cell tabular-nums whitespace-nowrap">
              <template v-if="row.before && row.after && row.before.projected_close !== row.after.projected_close">
                <span class="text-surface-400">{{ day(row.before.projected_close) }} to</span><br />
                {{ day(row.after.projected_close) }}
              </template>
              <template v-else>{{ day((row.after ?? row.before)!.projected_close) }}</template>
            </td>
            <td class="px-3 py-2.5 hidden lg:table-cell text-right tabular-nums whitespace-nowrap">
              <template v-if="row.before && row.after && row.before.amount !== row.after.amount">
                <span class="text-surface-400">{{ money(row.before.amount, currency) }} to</span><br />
                {{ money(row.after.amount, currency) }}
              </template>
              <template v-else>{{ money((row.after ?? row.before)!.amount, currency) }}</template>
            </td>
            <td class="px-3 py-2.5 text-right tabular-nums whitespace-nowrap text-surface-50">
              {{ signedMoney(row.period_effect, currency) }}
            </td>
          </tr>
          <tr v-if="openId === row.opportunity_id" :id="`detail-${row.opportunity_id}`" class="bg-accent-500/10">
            <td colspan="6" class="px-3 pb-4 md:pl-9">
              <p v-if="row.question" class="text-surface-50 font-medium">Ask {{ row.owner || 'the owner' }}: {{ row.question }}</p>
              <ul v-if="row.evidence.length" class="mt-2 space-y-1">
                <li v-for="fact in row.evidence" :key="fact">{{ fact }}</li>
              </ul>
              <p v-else class="mt-2">Nothing differs between the two exports.</p>
              <p class="mt-2 text-surface-400">{{ row.opportunity_id }}</p>
              <div class="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Was this worth discussing?">
                <span class="text-surface-300">Worth discussing?</span>
                <button
                  v-for="worth in [true, false]"
                  :key="String(worth)"
                  type="button"
                  class="px-3 py-1 rounded-md border"
                  :class="verdicts[row.opportunity_id] === worth
                    ? 'border-accent-500 bg-accent-500/20 text-accent-300'
                    : 'border-surface-600 text-surface-200 hover:bg-surface-800'"
                  :aria-pressed="verdicts[row.opportunity_id] === worth"
                  :disabled="saving"
                  @click="answer(row.opportunity_id, worth)"
                >
                  {{ worth ? 'Yes' : 'No' }}
                </button>
              </div>
            </td>
          </tr>
        </template>
      </tbody>
    </table>
  </div>
</template>
