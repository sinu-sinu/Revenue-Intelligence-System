<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, shallowRef } from 'vue'
import { RouterLink } from 'vue-router'
import { ArrowUpTrayIcon, CheckIcon } from '@heroicons/vue/20/solid'
import { discardUpload } from '@/api/client'
import type { Dataset, Inspection, LearnRequest, LearnResult } from '@/api/types'
import ColumnMatcher from '@/components/data/ColumnMatcher.vue'
import Notice from '@/components/layout/Notice.vue'
import PageBand from '@/components/layout/PageBand.vue'
import { useDatasetActions, useDatasets } from '@/composables/useDatasets'
import { count, errorText, percent } from '@/format'

const { data: datasets, active, error } = useDatasets()
const { inspect, learn, activate, rename, remove } = useDatasetActions()

const file = shallowRef<Inspection | null>(null)
const fileName = ref('')
const request = shallowRef<LearnRequest | null>(null)
const result = shallowRef<LearnResult | null>(null)
const matcher = ref<HTMLElement>()
const answer = ref<HTMLElement>()

async function onFile(event: Event) {
  const input = event.target as HTMLInputElement
  const chosen = input.files?.[0]
  input.value = '' // so a corrected file with the same name fires again
  if (!chosen) return
  file.value = result.value = null
  learn.reset()
  fileName.value = chosen.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim().slice(0, 60)
  fileName.value = fileName.value.charAt(0).toUpperCase() + fileName.value.slice(1)
  try {
    file.value = await inspect.mutateAsync(chosen)
    await nextTick()
    matcher.value?.scrollIntoView({ block: 'start' })
  } catch { /* shown below */ }
}

async function train(asked: LearnRequest) {
  request.value = asked
  result.value = null
  try {
    result.value = await learn.mutateAsync(asked)
    if (result.value.status === 'ready') file.value = null
    await nextTick()
    answer.value?.focus()
  } catch { /* shown below */ }
}
function leaveOut() {
  const { suspects } = result.value!
  const labels = suspects.map((s) => s.label)
  train({
    ...request.value!,
    facts: request.value!.facts.filter((f) => !labels.includes(f)),
    amount: suspects.some((s) => s.key === 'amount') ? null : request.value!.amount,
  })
}
const keepThem = () => train({ ...request.value!, keep: result.value!.suspects.map((s) => s.key) })

function cancel() {
  file.value = result.value = null
  learn.reset()
  discardUpload().catch(() => {}) // the next upload or restart clears it too
}
onBeforeUnmount(() => { if (file.value) cancel() })

const skipped = computed(() => {
  const s = result.value?.skipped
  if (!s) return ''
  const parts = [
    s.open && `${count(s.open)} still open`,
    s.no_date && `${count(s.no_date)} without a created date`,
    s.repeated && `${count(s.repeated)} with a repeated ID`,
  ].filter(Boolean)
  return parts.length ? `Rows skipped: ${parts.join(', ')}.` : ''
})
const facts = (d: Dataset) => d.facts.map((f) => (f === 'Deal size' ? 'Amount' : f)).join(', ')

const naming = ref('')
const newName = ref('')
function startNaming(d: Dataset) {
  naming.value = d.id
  newName.value = d.name
}
async function saveName() {
  if (newName.value.trim()) await rename.mutateAsync({ id: naming.value, name: newName.value.trim() }).catch(() => {})
  naming.value = ''
}
const deleting = ref('')
async function confirmDelete(id: string) {
  await remove.mutateAsync(id).catch(() => {})
  deleting.value = ''
}
const problem = computed(() => error.value || activate.error.value || rename.error.value || remove.error.value)
</script>

<template>
  <PageBand>
    <template #title>{{ active ? `Win chances come from ${active.name}` : 'Data' }}</template>
    <p class="mt-3 max-w-prose text-band-soft">
      The model looks at closed deals to learn what a winning deal looks like.
      {{ active?.sample ? 'Give it your own closed deals, so its chances fit your company.' : 'Add newer deals from time to time, because what wins can change.' }}
    </p>
    <div class="mt-6 text-sm">
      <label class="btn focus-within:outline focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-band-text">
        <ArrowUpTrayIcon class="h-4 w-4" aria-hidden="true" />
        {{ inspect.isPending.value ? 'Reading the file' : 'Upload closed deals' }}
        <input type="file" accept=".csv,text/csv" class="sr-only" :disabled="inspect.isPending.value || learn.isPending.value" @change="onFile" />
      </label>
    </div>
    <Notice v-if="inspect.error.value" role="alert" class="mt-4">{{ errorText(inspect.error.value) }}</Notice>

    <template #aside>
      <h2>What the file needs</h2>
      <ul class="mt-2 space-y-2 text-sm text-band-soft">
        <li>A CSV from your CRM, with one row per deal and any column names.</li>
        <li>At least 400 closed deals, with 100 or more won and 100 or more lost.</li>
        <li>A column that says won or lost, and facts you know when a deal opens, such as industry, region or lead source.</li>
        <li>Better with the date each deal was created.</li>
        <li>No names of people. There is no login, so anyone using this computer can see the deals.</li>
        <li>The file stays on this computer. After learning, the app deletes its copy and keeps up to 2,000 test deals to show you.</li>
      </ul>
    </template>
  </PageBand>

  <div class="mx-auto max-w-page space-y-8 px-2 pb-16 pt-6 sm:px-8">
    <div ref="answer" tabindex="-1" class="outline-none" :class="!result && !learn.error.value && 'hidden'">
      <section v-if="result?.status === 'ready'" class="sheet p-4 sm:p-6">
        <h2>Done. The app now uses {{ active?.name }}</h2>
        <p class="mt-1 max-w-prose">
          In a test on {{ count(result.metrics!.test_deals) }} deals it had not seen, its top picks closed
          {{ percent(result.metrics!.model.top_tenth_win_rate) }} of the time, against {{ percent(result.metrics!.test_win_rate) }} for all of them.
          {{ skipped }}
        </p>
        <p v-if="active" class="mt-2 max-w-prose">
          To see win chances on What changed, your weekly exports need these columns: {{ facts(active) }}.
        </p>
        <div class="mt-4 flex flex-wrap gap-3">
          <RouterLink to="/deals" class="btn">Try a deal</RouterLink>
          <RouterLink to="/accuracy" class="btn">See how accurate it is</RouterLink>
        </div>
      </section>
      <section v-else-if="result?.status === 'review'" class="sheet p-4 sm:p-6">
        <h2>Some facts may give the answer away</h2>
        <p class="mt-1 max-w-prose text-ink-soft">
          They were probably filled in after the deals closed. The model would look good in the test and fail on open deals.
        </p>
        <ul class="mt-3 max-w-prose text-sm">
          <li v-for="s in result.suspects" :key="s.key" class="border-b border-line py-2"><span class="font-medium">{{ s.label }}</span> <span class="text-ink-soft">{{ s.why }}</span></li>
        </ul>
        <div class="mt-4 flex flex-wrap gap-3">
          <button type="button" class="btn" aria-pressed="true" :disabled="learn.isPending.value" @click="leaveOut">Leave them out</button>
          <button type="button" class="btn" :disabled="learn.isPending.value" @click="keepThem">I know them at the start, keep them</button>
        </div>
      </section>
      <section v-else-if="result?.status === 'no_signal'" class="sheet p-4 sm:p-6">
        <h2>These facts did not predict who wins</h2>
        <p class="mt-1 max-w-prose">
          On {{ count(result.metrics!.test_deals) }} deals it had not seen, the model did no better than a simple rule. Nothing changed, and
          the app still uses {{ active?.name }}. {{ skipped }}
        </p>
        <p class="mt-2 max-w-prose text-ink-soft">
          Try adding facts such as industry, lead source or company size, or a longer history.
        </p>
      </section>
      <Notice v-else-if="learn.error.value" role="alert" class="sheet p-5">{{ errorText(learn.error.value) }}</Notice>
    </div>

    <div v-if="file" ref="matcher">
      <ColumnMatcher :key="file.draft" :file="file" :suggested-name="fileName" :busy="learn.isPending.value" @learn="train" @cancel="cancel" />
    </div>

    <section aria-labelledby="choose">
      <h2 id="choose" class="px-2 sm:px-0">Choose the deals to learn from</h2>
      <Notice v-if="problem" role="alert" class="mt-3">{{ errorText(problem) }}</Notice>
      <ul class="sheet mt-3 text-sm">
        <li v-for="d in datasets" :key="d.id" class="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 border-b border-line p-4 last:border-0 sm:px-6">
          <div class="min-w-0 max-w-prose flex-1 basis-72">
            <form v-if="naming === d.id" class="flex gap-2" @submit.prevent="saveName">
              <input v-model="newName" maxlength="60" class="field min-w-0 flex-1" aria-label="New name" @keydown.esc="naming = ''" />
              <button type="submit" class="btn">Save</button>
            </form>
            <h3 v-else class="break-words text-base font-semibold">{{ d.name }}</h3>
            <Notice v-if="d.problem" class="mt-1">{{ d.problem }}</Notice>
            <p v-else class="mt-0.5 text-ink-soft">
              {{ count(d.closed_deals) }} closed deals. Top picks closed {{ percent(d.top_tenth_win_rate!) }} of the time, against
              {{ percent(d.test_win_rate!) }} overall. Learned from {{ facts(d) }}.
            </p>
          </div>
          <div class="flex flex-wrap items-center gap-2">
            <template v-if="deleting === d.id">
              <span>Delete these deals?</span>
              <button type="button" class="btn" aria-pressed="true" :disabled="remove.isPending.value" @click="confirmDelete(d.id)">Delete</button>
              <button type="button" class="btn" @click="deleting = ''">Keep</button>
            </template>
            <template v-else>
              <template v-if="!d.sample">
                <button type="button" class="btn" :aria-label="`Rename ${d.name}`" @click="startNaming(d)">Rename</button>
                <button type="button" class="btn" :aria-label="`Delete ${d.name}`" @click="deleting = d.id">Delete</button>
              </template>
              <span v-if="d.active" class="inline-flex h-9 items-center gap-1.5 px-3 font-semibold"><CheckIcon class="h-4 w-4" aria-hidden="true" />In use</span>
              <button v-else type="button" class="btn" :aria-label="`Use ${d.name}`" :disabled="activate.isPending.value || !!d.problem" @click="activate.mutate(d.id)">Use</button>
            </template>
          </div>
        </li>
      </ul>
    </section>
  </div>
</template>
