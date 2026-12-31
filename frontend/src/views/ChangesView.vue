<script setup lang="ts">
import { computed, ref, shallowRef, watch } from 'vue'
import { RouterLink } from 'vue-router'
import { ArrowUpTrayIcon, XMarkIcon } from '@heroicons/vue/20/solid'
import ChangeTable from '@/components/changes/ChangeTable.vue'
import DealPanel from '@/components/changes/DealPanel.vue'
import Waterfall from '@/components/changes/Waterfall.vue'
import Notice from '@/components/layout/Notice.vue'
import PageBand from '@/components/layout/PageBand.vue'
import { useChanges, useImport, useSnapshots, useVerdict } from '@/composables/useChanges'
import { useMediaQuery } from '@/composables/useMediaQuery'
import { categoryLabels, type ChangeCategory, type ChangeReport, type ChangesRequest } from '@/api/types'
import { day, errorText, money, shortDay } from '@/format'
import { periodName, suggestedPeriods } from '@/periods'

type List = 'review' | 'changes' | 'largest'

const { data: snapshots, error: snapshotsError } = useSnapshots()

const earlier = ref('')
const later = ref('')
const start = ref('')
const end = ref('')
const customPeriod = ref(false)

// Blank values let the server choose: the newest two exports and the later one's quarter.
const request = computed<ChangesRequest>(() => ({
  earlier: earlier.value || undefined,
  later: later.value || undefined,
  ...(start.value && end.value ? { start: start.value, end: end.value } : {}),
}))
const canCompare = computed(() => (snapshots.value?.length ?? 0) > 1)
const { data, error, isFetching } = useChanges(request, canCompare)
// A rejected period returns no report. Keep the last one, so the dates stay editable.
const report = shallowRef<ChangeReport>()
watch(data, (value) => { if (value) report.value = value }, { immediate: true })
const problem = computed(() => snapshotsError.value || error.value)

const currency = ref('')
const current = computed(
  () => report.value?.currencies.find((c) => c.currency === currency.value)
    // Start with the currency holding the most open pipeline.
    ?? [...(report.value?.currencies ?? [])].sort((a, b) => b.opening + b.closing - a.opening - a.closing)[0],
)

const period = computed(() => report.value && { start: report.value.period_start, end: report.value.period_end })
const key = (p: { start: string; end: string }) => `${p.start}/${p.end}`
const periods = computed(() => {
  if (!report.value || !period.value) return []
  const options = suggestedPeriods(report.value.later.as_of)
  return options.some((p) => key(p) === key(period.value!)) ? options : [period.value, ...options]
})
function choosePeriod(value: string) {
  customPeriod.value = value === 'custom'
  if (customPeriod.value) {
    start.value = period.value!.start
    end.value = period.value!.end
  } else {
    [start.value, end.value] = value.split('/')
  }
}

const headline = computed(() => {
  const change = current.value!.closing - current.value!.opening
  const name = periodName(period.value!)
  if (!change) return `${name} pipeline did not change`
  return `${name} pipeline ${change < 0 ? 'fell' : 'rose'} ${money(Math.abs(change), current.value!.currency)}`
})
const gaps = computed(() => {
  const g = current.value?.data_gaps
  if (!g) return ''
  const parts = ([['amount', 'amount'], ['projected_close', 'close date'], ['owner', 'owner']] as const)
    .filter(([field]) => g[field])
    .map(([field, name]) => `${g[field]} open ${g[field] === 1 ? 'deal has' : 'deals have'} no ${name}`)
  return parts.join(', ').replace(/, ([^,]*)$/, ' and $1')
})
const daysOld = computed(() =>
  report.value ? Math.floor((Date.now() - Date.parse(report.value.later.as_of)) / 86_400_000) : 0,
)

// The deal list
const list = ref<List>('review')
const owner = ref('')
const category = ref<ChangeCategory | null>(null)
const selected = ref<string | null>(null)
const wide = useMediaQuery('(min-width: 1100px)')

const lists = computed(() => [
  { key: 'review' as const, label: 'Review first', count: current.value!.review.length },
  { key: 'changes' as const, label: 'All changes', count: current.value!.changes.length },
  { key: 'largest' as const, label: 'Largest open deals', count: current.value!.largest.length },
])
const heading = computed(() => {
  if (category.value) return { title: categoryLabels[category.value], text: 'Every deal behind that bar.' }
  const pick = 'Pick a deal to see what to ask its owner.'
  return {
    review: { title: 'Talk about these first', text: `The changes that matter most to ${periodName(period.value!)}. ${pick}` },
    changes: { title: 'Everything that changed', text: `Biggest effect first. ${pick}` },
    largest: { title: 'Largest open deals', text: 'Whether or not anything changed.' },
  }[list.value]
})
const owners = computed(() =>
  [...new Set([...(current.value?.changes ?? []), ...(current.value?.largest ?? [])].map((c) => c.owner).filter(Boolean))].sort(),
)
const rows = computed(() =>
  (current.value?.[list.value] ?? []).filter(
    (c) => (!owner.value || c.owner === owner.value) && (!category.value || c.categories.includes(category.value)),
  ),
)
const emptyList = computed(() => {
  if (owner.value) return `No deals in this list belong to ${owner.value}.`
  return list.value === 'largest' ? 'The later export has no open deals.' : 'No open deals changed between these exports.'
})
const open = computed(() => rows.value.find((r) => r.opportunity_id === selected.value))

// Picking a bar in the chart means "show me those deals", wherever they are listed.
watch(category, (value) => { if (value) list.value = 'changes' })
watch([rows, wide], () => {
  if (!open.value) selected.value = wide.value ? rows.value[0]?.opportunity_id ?? null : null
}, { immediate: true })
watch(() => current.value?.currency, () => { owner.value = ''; category.value = null })
watch(() => current.value?.bridge, (bridge) => {
  if (category.value && !bridge?.some((b) => b.category === category.value)) category.value = null
})
function chooseList(value: List) {
  category.value = null
  list.value = value
}

function tally(name: 'review' | 'largest') {
  const answers = (current.value?.[name] ?? [])
    .map((c) => report.value!.verdicts[c.opportunity_id])
    .filter((v) => v !== undefined)
  return { yes: answers.filter(Boolean).length, answered: answers.length }
}
const tallies = computed(() => ({ review: tally('review'), largest: tally('largest') }))

const verdict = useVerdict()
function saveVerdict(id: string, worth: boolean | null) {
  verdict.mutate({
    earlier: report.value!.earlier.id,
    later: report.value!.later.id,
    opportunity_id: id,
    worth_discussing: worth,
  })
}

const importer = useImport()
const imported = ref<string[]>([])
const importProblems = ref<string[]>([])
async function onFiles(event: Event) {
  const input = event.target as HTMLInputElement
  imported.value = []
  importProblems.value = []
  for (const file of [...(input.files ?? [])]) {
    try {
      const { snapshot, created } = await importer.mutateAsync(file)
      imported.value.push(created ? `Imported ${snapshot.rows} deals from ${file.name}.` : `${file.name} was already imported.`)
    } catch (e: any) {
      importProblems.value.push(`${file.name}: ${errorText(e)}`, ...(e.response?.data?.detail?.problems ?? []))
    }
  }
  if (imported.value.length) {
    earlier.value = later.value = start.value = end.value = ''
    customPeriod.value = false
  }
  // Clear it, so choosing a corrected file with the same name fires again.
  input.value = ''
}
</script>

<template>
  <PageBand>
    <template #title>
      <template v-if="report && current && canCompare && !problem">{{ headline }}</template>
      <template v-else>What changed</template>
    </template>

    <p v-if="report && current && canCompare && !problem" class="mt-3 max-w-prose text-band-soft">
      <template v-if="current.opening === current.closing">
        The open deals due in {{ periodName(period!) }} were worth {{ money(current.closing, current.currency) }} on both
        {{ day(report.earlier.as_of) }} and {{ day(report.later.as_of) }}.
      </template>
      <template v-else>
        The open deals due in {{ periodName(period!) }} were worth {{ money(current.opening, current.currency) }} on
        {{ day(report.earlier.as_of) }}, and {{ money(current.closing, current.currency) }} on {{ day(report.later.as_of) }}.
      </template>
    </p>

    <form v-if="report && canCompare" class="mt-6 flex flex-wrap gap-x-3 gap-y-4 text-sm" @submit.prevent>
      <label>
        <span class="mb-1 block text-band-soft">From export</span>
        <select class="field" :value="earlier || report.earlier.id" @change="earlier = ($event.target as HTMLSelectElement).value">
          <option v-for="s in snapshots" :key="s.id" :value="s.id">{{ day(s.as_of) }}</option>
        </select>
      </label>
      <label>
        <span class="mb-1 block text-band-soft">To export</span>
        <select class="field" :value="later || report.later.id" @change="later = ($event.target as HTMLSelectElement).value">
          <option v-for="s in snapshots" :key="s.id" :value="s.id">{{ day(s.as_of) }}</option>
        </select>
      </label>
      <label>
        <span class="mb-1 block text-band-soft">Deals due in</span>
        <select class="field" :value="customPeriod ? 'custom' : key(period!)" @change="choosePeriod(($event.target as HTMLSelectElement).value)">
          <option v-for="p in periods" :key="key(p)" :value="key(p)">{{ periodName(p) }}</option>
          <option value="custom">Custom dates</option>
        </select>
      </label>
      <label v-if="report.currencies.length > 1">
        <span class="mb-1 block text-band-soft">Currency</span>
        <select class="field" :value="current?.currency" @change="currency = ($event.target as HTMLSelectElement).value">
          <option v-for="c in report.currencies" :key="c.currency">{{ c.currency }}</option>
        </select>
      </label>
      <div v-if="customPeriod" class="flex w-full gap-3">
        <label>
          <span class="mb-1 block text-band-soft">First day</span>
          <input v-model="start" type="date" class="field" />
        </label>
        <label>
          <span class="mb-1 block text-band-soft">Last day</span>
          <input v-model="end" type="date" class="field" />
        </label>
      </div>
    </form>

    <div class="mt-7 flex flex-wrap items-center gap-x-4 gap-y-2 text-sm">
      <label class="btn focus-within:outline focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-band-text">
        <ArrowUpTrayIcon class="h-4 w-4" aria-hidden="true" />
        {{ importer.isPending.value ? 'Importing' : 'Import exports' }}
        <input type="file" accept=".csv,text/csv" multiple class="sr-only" :disabled="importer.isPending.value" @change="onFiles" />
      </label>
      <p class="max-w-xs text-band-soft">
        <template v-if="canCompare && report?.later.sample">You are looking at fictional deals. Import two CSV exports to replace them.</template>
        <template v-else-if="canCompare && report">The latest export is {{ daysOld < 1 ? 'from today' : `${daysOld} ${daysOld === 1 ? 'day' : 'days'} old` }}.</template>
        There is no login, so use anonymized files.
      </p>
    </div>

    <div aria-live="polite">
      <p v-for="line in imported" :key="line" class="mt-4 text-sm">{{ line }}</p>
      <Notice v-if="importProblems.length" class="mt-4">
        <ul class="space-y-1"><li v-for="(line, i) in importProblems" :key="i" class="break-words">{{ line }}</li></ul>
      </Notice>
    </div>

    <details v-if="report && current && canCompare && !problem" class="mt-6 max-w-prose text-sm">
      <summary class="w-fit cursor-pointer underline underline-offset-2">How to read this page</summary>
      <ul class="mt-3 space-y-2 text-band-soft">
        <li>The bars explain the change, from the total on {{ shortDay(report.earlier.as_of) }} at the top to the total on {{ shortDay(report.later.as_of) }} at the bottom. Blue adds money and rust takes it away. Won deals are pale, because leaving the list that way is good.</li>
        <li>Choose a bar to list its deals. Choose a deal to see what to ask its owner.</li>
        <li>On a deal’s date line, the hollow dot is the old close date and the solid dot is the new one. Past the vertical line, the deal no longer counts for {{ periodName(period!) }}.</li>
        <li>Win chance is the model’s estimate that the deal will close at all, not that it will close on time.</li>
      </ul>
    </details>

    <template v-if="report && current && canCompare && !problem" #aside>
      <Waterfall v-model="category" :report="current" :from="report.earlier.as_of" :to="report.later.as_of" :aria-busy="isFetching" />
      <Notice v-if="!current.reconciled" role="alert" class="mt-4 font-semibold">
        These changes do not add up to the difference. Do not use this report.
      </Notice>
      <Notice v-if="gaps" class="mt-4 text-band-soft">
        {{ gaps }}.
        <template v-if="current.data_gaps.amount || current.data_gaps.projected_close">
          Without an amount or a close date, a deal is not counted in these totals.
        </template>
      </Notice>
    </template>
  </PageBand>

  <div class="mx-auto max-w-page px-2 pb-16 sm:px-8">
    <Notice v-if="problem" role="alert" class="sheet mt-6 p-5">{{ errorText(problem) }}</Notice>
    <p v-else-if="snapshots && !canCompare" class="sheet mt-6 p-5">
      {{ snapshots.length ? 'One export is imported. Import a second one from a different date to compare them.' : 'Import two exports to compare them.' }}
    </p>
    <p v-else-if="!report" class="mt-6 px-2 text-ink-soft">Loading changes</p>

    <section v-if="report && current && canCompare && !problem" class="mt-6" aria-labelledby="deals">
      <div class="mb-3 px-2 sm:px-0">
        <h2 id="deals">{{ heading.title }}</h2>
        <p class="text-ink-soft">{{ heading.text }}</p>
        <Notice v-if="current.no_chances" class="mt-2 max-w-prose">
          {{ current.no_chances }} <RouterLink to="/data" class="link">See the data</RouterLink>
        </Notice>
      </div>
      <div class="mb-3 flex flex-wrap items-center justify-between gap-3 px-2 sm:px-0">
        <div class="flex flex-wrap gap-2" role="group" aria-label="Deal list">
          <button
            v-for="item in lists"
            :key="item.key"
            type="button"
            class="btn"
            :aria-pressed="list === item.key && !category"
            @click="chooseList(item.key)"
          >
            {{ item.label }} <span class="opacity-70">{{ item.count }}</span>
          </button>
          <button v-if="category" type="button" class="btn" aria-pressed="true" @click="category = null">
            {{ categoryLabels[category] }}
            <XMarkIcon class="h-4 w-4" aria-hidden="true" /><span class="sr-only">Clear this filter</span>
          </button>
        </div>
        <label class="flex items-center gap-2 text-sm">
          <span class="text-ink-soft">Owner</span>
          <select v-model="owner" class="field">
            <option value="">All owners</option>
            <option v-for="name in owners" :key="name">{{ name }}</option>
          </select>
        </label>
      </div>

      <div class="sheet flex items-start">
        <div class="min-w-0 flex-1 pb-2">
          <ChangeTable
            v-if="rows.length"
            v-model="selected"
            :rows="rows"
            :report="report"
            :currency="current.currency"
            :inline="!wide"
          >
            <template #detail="{ row }">
              <DealPanel :row="row" :report="report" :currency="current.currency" :saving="verdict.isPending.value" @verdict="saveVerdict(row.opportunity_id, $event)" />
            </template>
          </ChangeTable>
          <p v-else class="p-6">
            {{ emptyList }}
          </p>
        </div>
        <aside v-if="wide && open" aria-label="Selected deal" class="sticky top-0 w-[22rem] flex-shrink-0 self-stretch border-l border-line">
          <div class="sticky top-0 max-h-screen overflow-y-auto p-6">
            <DealPanel :row="open" :report="report" :currency="current.currency" :saving="verdict.isPending.value" @verdict="saveVerdict(open.opportunity_id, $event)" />
          </div>
        </aside>
      </div>

      <Notice v-if="verdict.error.value" role="alert" class="mt-3">
        Your answer was not saved. {{ errorText(verdict.error.value) }}
      </Notice>
      <p v-if="tallies.review.answered || tallies.largest.answered" class="mt-3 px-2 text-sm text-ink-soft sm:px-0">
        Worth discussing so far: {{ tallies.review.yes }} of {{ tallies.review.answered }} answered in Review first,
        {{ tallies.largest.yes }} of {{ tallies.largest.answered }} in Largest open deals.
      </p>
    </section>
  </div>
</template>
