<script setup lang="ts">
import { computed, reactive, ref, watch } from 'vue'
import Notice from '@/components/layout/Notice.vue'
import type { Column, Inspection, LearnRequest } from '@/api/types'
import { count, percent } from '@/format'

const props = defineProps<{ file: Inspection; suggestedName: string; busy: boolean }>()
const emit = defineEmits<{ learn: [request: LearnRequest]; cancel: [] }>()

const { guess } = props.file
const roles = reactive({
  result: guess.result ?? '',
  amount: guess.amount ?? '',
  created: guess.created ?? '',
  deal_id: guess.deal_id ?? '',
})
const meaning = reactive<Record<string, 'won' | 'lost' | ''>>({})
const ticked = reactive(new Set(props.file.columns.filter((c) => c.tick).map((c) => c.name)))
const name = ref(props.suggestedName)
const currency = ref('USD')
const order = ref<'' | 'day' | 'month'>('')

const column = (name: string) => props.file.columns.find((c) => c.name === name)
const resultColumns = computed(() => props.file.columns.filter((c) => c.values.length > 1))
watch(() => roles.result, (chosen) => {
  for (const key of Object.keys(meaning)) delete meaning[key]
  for (const value of column(chosen)?.values ?? []) {
    if (chosen === guess.result) meaning[value] = guess.won.includes(value) ? 'won' : guess.lost.includes(value) ? 'lost' : ''
    else meaning[value] = /lost|loss/i.test(value) ? 'lost' : /\bwon\b/i.test(value) ? 'won' : ''
  }
}, { immediate: true })

const used = computed(() => new Set(Object.values(roles).filter(Boolean)))
const facts = computed(() => props.file.columns.filter((c) => !used.value.has(c.name) && c.kind !== 'date' && c.kind !== 'blank'))
const chosen = computed(() => facts.value.filter((c) => ticked.has(c.name)))
const asksOrder = computed(() => !!column(roles.created)?.ambiguous_dates)
const values = (kind: 'won' | 'lost') => Object.keys(meaning).filter((v) => meaning[v] === kind)

const missing = computed(() => {
  if (!roles.result) return 'Choose the column that says whether a deal was won or lost.'
  if (!values('won').length || !values('lost').length) return 'Say which values mean won and which mean lost.'
  if (asksOrder.value && !order.value) return 'Say whether the day or the month comes first in the created date.'
  if (!chosen.value.length && !roles.amount) return 'Tick at least one fact.'
  if (!/^[A-Za-z]{3}$/.test(currency.value)) return 'Enter a three-letter currency code, such as USD.'
  if (!name.value.trim()) return 'Give these deals a name.'
  return ''
})
const example = (c: Column) => c.examples.join(', ')

function submit() {
  emit('learn', {
    draft: props.file.draft,
    name: name.value.trim(),
    currency: currency.value.toUpperCase(),
    result: roles.result,
    won: values('won'),
    lost: values('lost'),
    amount: roles.amount || null,
    created: roles.created || null,
    day_first: asksOrder.value ? order.value === 'day' : null,
    deal_id: roles.deal_id || null,
    facts: chosen.value.map((c) => c.name),
    keep: [],
  })
}
</script>

<template>
  <form class="sheet p-4 sm:p-6" @submit.prevent="submit">
    <h2>Check that the app read your columns correctly</h2>
    <p class="mt-1 max-w-prose text-ink-soft">
      The file has {{ count(file.rows) }} deals. Correct any wrong guess below.
    </p>

    <div class="mt-6 grid gap-x-14 gap-y-8 lg:grid-cols-2">
      <fieldset class="min-w-0">
        <legend class="font-semibold">How did each deal end?</legend>
        <label class="mt-3 block text-sm">
          <span class="mb-1 block text-ink-soft">Result column</span>
          <select v-model="roles.result" class="field w-full max-w-xs">
            <option value="" disabled>Choose a column</option>
            <option v-for="c in resultColumns" :key="c.name">{{ c.name }}</option>
          </select>
        </label>
        <ul v-if="roles.result" class="mt-3 max-h-72 max-w-md overflow-y-auto text-sm">
          <li v-for="(_, value) in meaning" :key="value" class="flex items-center justify-between gap-3 border-b border-line py-1.5">
            <span class="min-w-0 break-words">{{ value || 'Blank' }}</span>
            <select v-model="meaning[value]" class="field flex-shrink-0" :aria-label="`${value} means`">
              <option value="won">Won</option>
              <option value="lost">Lost</option>
              <option value="">Still open, skip</option>
            </select>
          </li>
        </ul>
      </fieldset>

      <fieldset class="min-w-0">
        <legend class="font-semibold">Columns with a special meaning</legend>
        <div class="mt-3 grid max-w-md grid-cols-[minmax(0,1fr)_6rem] gap-x-3 gap-y-4 text-sm">
          <label>
            <span class="mb-1 block text-ink-soft">Amount</span>
            <select v-model="roles.amount" class="field w-full">
              <option value="">Not in this file</option>
              <option v-for="c in file.columns.filter((c) => c.kind === 'number')" :key="c.name">{{ c.name }}</option>
            </select>
          </label>
          <label>
            <span class="mb-1 block text-ink-soft">Currency</span>
            <input v-model="currency" maxlength="3" class="field w-full uppercase" :disabled="!roles.amount" />
          </label>
          <label class="col-span-2">
            <span class="mb-1 block text-ink-soft">Date the deal was created</span>
            <select v-model="roles.created" class="field w-full">
              <option value="">Not in this file</option>
              <option v-for="c in file.columns.filter((c) => c.kind === 'date')" :key="c.name">{{ c.name }}</option>
            </select>
            <span class="mt-1 block text-ink-soft">Used to test on the newest deals, which is the fairest test.</span>
          </label>
          <label v-if="asksOrder" class="col-span-2">
            <span class="mb-1 block text-ink-soft">In {{ column(roles.created)!.examples[0] }}, which comes first?</span>
            <select v-model="order" class="field w-full">
              <option value="" disabled>Choose one</option>
              <option value="day">The day</option>
              <option value="month">The month</option>
            </select>
          </label>
          <label class="col-span-2">
            <span class="mb-1 block text-ink-soft">Deal ID</span>
            <select v-model="roles.deal_id" class="field w-full">
              <option value="">Not in this file</option>
              <option v-for="c in file.columns.filter((c) => c.kind !== 'blank')" :key="c.name">{{ c.name }}</option>
            </select>
          </label>
        </div>
      </fieldset>
    </div>

    <fieldset class="mt-8">
      <legend class="font-semibold">What may the model learn from?</legend>
      <p class="mt-1 max-w-prose text-sm text-ink-soft">
        Tick only what you know when a deal opens. A fact filled in later, such as a loss reason, would make the test look
        better than it really is.
      </p>
      <ul class="mt-3 grid gap-x-14 text-sm lg:grid-cols-2">
        <li v-for="c in facts" :key="c.name" class="border-b border-line">
          <label class="flex cursor-pointer gap-3 py-2.5">
            <input
              type="checkbox"
              class="mt-0.5 h-4 w-4 flex-shrink-0 accent-ink"
              :checked="ticked.has(c.name)"
              @change="ticked.has(c.name) ? ticked.delete(c.name) : ticked.add(c.name)"
            />
            <span class="min-w-0">
              <span class="font-medium">{{ c.name }}</span>
              <span class="block truncate text-ink-soft">{{ example(c) }}<template v-if="c.blank > 0.05"> ({{ percent(c.blank) }} blank)</template></span>
              <span v-if="c.why_not" class="block text-ink-soft">{{ c.why_not }}</span>
            </span>
          </label>
        </li>
      </ul>
    </fieldset>

    <div class="mt-8 flex flex-wrap items-end gap-3 text-sm">
      <label class="w-full max-w-xs">
        <span class="mb-1 block text-ink-soft">Name for these deals</span>
        <input v-model="name" maxlength="60" class="field w-full" />
      </label>
      <button type="submit" class="btn" aria-pressed="true" :disabled="!!missing || busy">{{ busy ? 'Learning' : 'Learn from these deals' }}</button>
      <button type="button" class="btn" :disabled="busy" @click="emit('cancel')">Cancel</button>
    </div>
    <Notice v-if="missing" class="mt-3">{{ missing }}</Notice>
  </form>
</template>
