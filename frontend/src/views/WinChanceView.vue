<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { RouterLink, useRoute } from 'vue-router'
import Notice from '@/components/layout/Notice.vue'
import PageBand from '@/components/layout/PageBand.vue'
import Reasons from '@/components/model/Reasons.vue'
import { useModel, usePrediction } from '@/composables/useDeals'
import type { Facts, ModelField } from '@/api/types'
import { count, errorText, percent } from '@/format'

const route = useRoute()
const { data: report, error } = useModel()

// Starts with an example near the average, or with the one this page was opened for.
const deal = ref<Facts>({})
const untouched = ref(true)
const name = computed(() => (typeof route.query._deal === 'string' ? route.query._deal : ''))
watch([() => report.value?.id, () => route.query], () => {
  if (!report.value || route.path !== '/deals') return
  deal.value = Object.fromEntries(report.value.fields.map((f) => {
    const given = route.query[f.key]
    if (typeof given === 'string') return [f.key, f.type === 'number' ? Number(given) : known(f, given)]
    return [f.key, name.value && f.blanks ? null : report.value!.example[f.key]]
  }))
  untouched.value = !name.value
}, { immediate: true })

/** The model matches choices without case, so the menu should too. */
function known(field: ModelField, value: string) {
  return field.choices.find((c) => c.toLowerCase() === value.trim().toLowerCase()) ?? value
}
function choices(field: ModelField) {
  const now = deal.value[field.key]
  return typeof now === 'string' && now && !field.choices.includes(now) ? [now, ...field.choices] : field.choices
}
function valid(field: ModelField) {
  const value = deal.value[field.key]
  if (field.type === 'choice') return true
  if (value === '' || value === null) return field.blanks
  return typeof value === 'number' && Number.isFinite(value) && (field.key !== 'amount' || value >= 0)
}
const complete = computed(() => !!report.value && report.value.fields.every((f) => f.key in deal.value && valid(f)))

const asked = ref<Facts | null>(null)
let timer: ReturnType<typeof setTimeout>
watch(deal, () => {
  clearTimeout(timer)
  timer = setTimeout(() => {
    if (complete.value) asked.value = Object.fromEntries(Object.entries(deal.value).map(([k, v]) => [k, v === '' ? null : v]))
  }, asked.value ? 200 : 0)
}, { deep: true, immediate: true })
const { data: prediction, error: predictionError } = usePrediction(asked)

const inHundred = computed(() => {
  const wins = Math.round(prediction.value!.win_chance * 100)
  return `Of 100 deals like this, about ${wins} would close. The average is ${Math.round(prediction.value!.average * 100)}.`
})
</script>

<template>
  <PageBand>
    <template #title>
      <span v-if="prediction && name">{{ name }} is {{ percent(prediction.win_chance) }} likely to close</span>
      <span v-else-if="prediction">{{ untouched ? 'This example' : 'Your' }} deal is {{ percent(prediction.win_chance) }} likely to close</span>
      <template v-else>Win chance</template>
    </template>
    <p v-if="prediction" class="mt-3 max-w-prose text-band-soft" aria-live="polite">
      {{ inHundred }} {{ untouched ? 'Replace the details below with your own deal.' : 'Change a detail to see what would help.' }}
    </p>
    <Notice v-if="predictionError || error" role="alert" class="mt-4">{{ errorText(predictionError || error) }}</Notice>

    <form v-if="report" class="mt-6 grid max-w-xl grid-cols-2 gap-x-3 gap-y-4 text-sm sm:grid-cols-3" @submit.prevent @input="untouched = false">
      <label v-for="field in report.fields" :key="field.key" class="min-w-0">
        <span class="mb-1 block truncate text-band-soft" :title="field.label">{{ field.key === 'amount' ? `Amount in ${report.currency}` : field.label }}</span>
        <template v-if="field.type === 'number'">
          <input v-model.number="deal[field.key]" type="number" step="any" :min="field.key === 'amount' ? 0 : undefined" class="field w-full" :aria-invalid="!valid(field)" />
          <span v-if="!valid(field)" class="mt-1 block">{{ field.key === 'amount' ? 'Enter an amount of 0 or more.' : 'Enter a number.' }}</span>
          <span v-else-if="field.key === 'amount'" class="mt-1 block text-band-soft">Only the size range counts</span>
        </template>
        <select v-else v-model="deal[field.key]" class="field w-full">
          <option v-if="field.blanks || !deal[field.key]" :value="null">Not known</option>
          <option v-for="choice in choices(field)" :key="choice">{{ choice }}</option>
        </select>
      </label>
    </form>

    <template v-if="prediction" #aside>
      <h2>Why this chance</h2>
      <p class="mb-3 text-sm text-band-soft">Percentage points each fact adds or takes away. Blue helps and rust hurts.</p>
      <Reasons :reasons="prediction.reasons" on-band />
      <p class="mt-3 text-sm text-band-soft">Each bar shows what the chance would lose or gain without that fact. They do not add up to the chance.</p>
    </template>
  </PageBand>

  <section v-if="report" class="mx-auto max-w-page px-2 pb-16 pt-6 sm:px-8">
    <div class="sheet grid gap-x-14 gap-y-6 p-4 sm:p-6 md:grid-cols-2">
      <div>
        <h2>Can you trust it?</h2>
        <p class="mt-1 max-w-prose">
          In a test on {{ count(report.metrics.test_deals) }} past deals, the tenth it rated highest closed
          {{ percent(report.metrics.model.top_tenth_win_rate) }} of the time. Across all of them,
          {{ percent(report.metrics.test_win_rate) }} closed.
        </p>
        <RouterLink to="/accuracy" class="link mt-2 inline-block">See how accurate it is</RouterLink>
      </div>
      <div>
        <h2>What does it know?</h2>
        <p class="mt-1 max-w-prose">
          Only the facts above, compared with {{ count(report.deals.train + report.deals.calibrate) }} closed deals
          ({{ report.name }}). It does not know about your meetings, the buyer’s budget or how the deal has moved.
        </p>
        <RouterLink to="/data" class="link mt-2 inline-block">Change the deals it learns from</RouterLink>
      </div>
    </div>
  </section>
</template>
