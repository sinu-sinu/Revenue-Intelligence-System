<script setup lang="ts">
import { computed, ref } from 'vue'
import ChangeTable from '@/components/changes/ChangeTable.vue'
import { useChanges, useImport, useSnapshots, useVerdict } from '@/composables/useChanges'
import { categoryLabels, type ChangesRequest, type Snapshot } from '@/api/types'
import { day, errorText, money, signedMoney } from '@/format'

type List = 'review' | 'largest' | 'changes'

const { data: snapshots, error: snapshotsError } = useSnapshots()

const earlier = ref('')
const later = ref('')
const start = ref('')
const end = ref('')
const currency = ref('')
const list = ref<List>('review')
const owner = ref('')

// Blank values let the server choose: the newest two exports and the later one's quarter.
const request = computed<ChangesRequest>(() => ({
  earlier: earlier.value || undefined,
  later: later.value || undefined,
  ...(start.value && end.value ? { start: start.value, end: end.value } : {}),
}))
const canCompare = computed(() => (snapshots.value?.length ?? 0) > 1)
const { data: report, error, isFetching } = useChanges(request, canCompare)

const current = computed(
  () => report.value?.currencies.find((c) => c.currency === currency.value)
    // Start with the currency holding the most open pipeline.
    ?? [...(report.value?.currencies ?? [])].sort((a, b) => b.opening + b.closing - a.opening - a.closing)[0],
)
const owners = computed(() =>
  [...new Set((current.value?.changes ?? []).map((c) => c.owner).filter(Boolean))].sort(),
)
const rows = computed(() =>
  (current.value?.[list.value] ?? []).filter((c) => !owner.value || c.owner === owner.value),
)
const gaps = computed(() => {
  const g = current.value?.data_gaps
  if (!g) return []
  return ([['amount', 'amount'], ['projected_close', 'projected close'], ['owner', 'owner']] as const)
    .filter(([key]) => g[key])
    .map(([key, name]) => `${g[key]} open ${g[key] === 1 ? 'deal has' : 'deals have'} no ${name}`)
})

function tally(name: 'review' | 'largest') {
  const answers = (current.value?.[name] ?? [])
    .map((c) => report.value!.verdicts[c.opportunity_id])
    .filter((v) => v !== undefined)
  return { yes: answers.filter(Boolean).length, answered: answers.length }
}
const tallies = computed(() => ({ review: tally('review'), largest: tally('largest') }))

const lists = computed(() => [
  { key: 'review' as const, label: `Review first (${current.value?.review.length ?? 0})` },
  { key: 'changes' as const, label: `All changes (${current.value?.changes.length ?? 0})` },
  { key: 'largest' as const, label: `Largest open deals (${current.value?.largest.length ?? 0})` },
])

const importer = useImport()
const importMessage = ref('')
const importProblems = ref<string[]>([])
const fileInput = ref<HTMLInputElement>()

async function onFiles(event: Event) {
  const files = [...((event.target as HTMLInputElement).files ?? [])]
  importProblems.value = []
  const done: string[] = []
  for (const file of files) {
    try {
      const { snapshot, created } = await importer.mutateAsync(file)
      done.push(`${file.name}: ${created ? `imported ${snapshot.rows} deals` : 'already imported'}.`)
    } catch (e: any) {
      importProblems.value.push(`${file.name}: ${errorText(e)}`, ...(e.response?.data?.detail?.problems ?? []))
    }
  }
  importMessage.value = done.join(' ')
  if (done.length) {
    earlier.value = ''
    later.value = ''
  }
  // Clear it, so choosing a corrected file with the same name fires again.
  if (fileInput.value) fileInput.value.value = ''
}

const verdict = useVerdict()
function saveVerdict(id: string, worth: boolean | null) {
  verdict.mutate({
    earlier: report.value!.earlier.id,
    later: report.value!.later.id,
    opportunity_id: id,
    worth_discussing: worth,
  })
}

function optionLabel(s: Snapshot) {
  return `${day(s.as_of)} (${s.rows} deals)`
}
const daysOld = computed(() =>
  report.value ? Math.floor((Date.now() - Date.parse(report.value.later.as_of)) / 86_400_000) : 0,
)
const field = 'bg-surface-900 border border-surface-700 rounded-md px-3 py-2 text-sm text-surface-100'
const select = `${field} pr-10`
</script>

<template>
  <div class="space-y-8">
    <header class="flex flex-wrap items-start justify-between gap-4">
      <div>
        <h1 class="text-2xl font-semibold text-surface-50">Pipeline changes</h1>
        <p v-if="report" class="mt-1 text-surface-300">
          {{ day(report.earlier.as_of) }} to {{ day(report.later.as_of) }}, for deals due
          {{ day(report.period_start) }} to {{ day(report.period_end) }}
        </p>
        <p v-if="report?.later.sample" class="mt-1 text-amber-300">
          Fictional sample data. Import two exports to see your own.
        </p>
        <p v-else-if="report" class="mt-1" :class="daysOld > 7 ? 'text-amber-300' : 'text-surface-400'">
          Latest export is {{ daysOld === 0 ? 'from today' : `${daysOld} ${daysOld === 1 ? 'day' : 'days'} old` }}.
        </p>
      </div>
      <div>
        <label class="inline-block px-4 py-2 rounded-md bg-accent-500 text-surface-950 text-sm font-semibold cursor-pointer hover:bg-accent-400 focus-within:outline focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-accent-400">
          {{ importer.isPending.value ? 'Importing' : 'Import exports' }}
          <input ref="fileInput" type="file" accept=".csv,text/csv" multiple class="sr-only" :disabled="importer.isPending.value" @change="onFiles" />
        </label>
        <p class="mt-1 text-xs text-surface-400 max-w-[16rem]">Anonymized CSV files only. There is no login, and copies stay on this computer.</p>
      </div>
    </header>

    <div aria-live="polite">
      <p v-if="importMessage" class="text-surface-200">{{ importMessage }}</p>
      <div v-if="importProblems.length" class="mt-2 border border-amber-500/40 rounded-lg p-4 text-sm">
        <ul class="space-y-1 text-amber-200">
          <li v-for="(problem, i) in importProblems" :key="i">{{ problem }}</li>
        </ul>
      </div>
    </div>

    <form class="flex flex-wrap gap-4 text-sm" @submit.prevent>
      <label class="space-y-1">
        <span class="block text-surface-400">Compare</span>
        <select v-model="earlier" :class="select">
          <option value="">Previous export</option>
          <option v-for="s in snapshots" :key="s.id" :value="s.id">{{ optionLabel(s) }}</option>
        </select>
      </label>
      <label class="space-y-1">
        <span class="block text-surface-400">With</span>
        <select v-model="later" :class="select">
          <option value="">Newest export</option>
          <option v-for="s in snapshots" :key="s.id" :value="s.id">{{ optionLabel(s) }}</option>
        </select>
      </label>
      <label class="space-y-1">
        <span class="block text-surface-400">Period start</span>
        <input v-model="start" type="date" :class="field" />
      </label>
      <label class="space-y-1">
        <span class="block text-surface-400">Period end</span>
        <input v-model="end" type="date" :class="field" />
      </label>
      <label v-if="(report?.currencies.length ?? 0) > 1" class="space-y-1">
        <span class="block text-surface-400">Currency</span>
        <select :value="current?.currency" :class="select" @change="currency = ($event.target as HTMLSelectElement).value">
          <option v-for="c in report!.currencies" :key="c.currency">{{ c.currency }}</option>
        </select>
      </label>
    </form>
    <p v-if="!start !== !end" class="text-sm text-amber-300">Set both dates to change the period.</p>

    <p v-if="snapshotsError || error" role="alert" class="border border-amber-500/40 rounded-lg p-4 text-amber-200">
      {{ errorText(snapshotsError || error) }}
    </p>
    <p v-else-if="snapshots && !canCompare" class="border border-surface-800 rounded-lg p-4">
      {{ snapshots.length ? 'One export is imported. Import a second one with a different as-of date to compare them.' : 'Import two exports to compare them.' }}
    </p>
    <p v-else-if="!report" class="text-surface-400">Loading changes</p>

    <template v-if="report && current && !error">
      <section aria-labelledby="balance" :aria-busy="isFetching">
        <h2 id="balance" class="text-lg font-semibold text-surface-50">Open pipeline due in the period</h2>
        <p class="mt-1 text-xl tabular-nums text-surface-100">
          {{ money(current.opening, current.currency) }} to {{ money(current.closing, current.currency) }}
          <span class="text-surface-300 text-base">({{ signedMoney(current.closing - current.opening, current.currency) }})</span>
        </p>
        <p v-if="!current.reconciled" role="alert" class="mt-2 text-amber-300">
          These changes do not add up to the difference. Do not use this report.
        </p>
        <div class="mt-3 overflow-x-auto">
          <table class="text-sm tabular-nums w-full max-w-2xl">
            <thead class="text-surface-400 text-left">
              <tr>
                <th scope="col" class="py-1.5 pr-4 font-medium">Change</th>
                <th scope="col" class="py-1.5 px-4 font-medium text-right">Deals</th>
                <th scope="col" class="py-1.5 px-4 font-medium text-right hidden sm:table-cell">Increases</th>
                <th scope="col" class="py-1.5 px-4 font-medium text-right hidden sm:table-cell">Decreases</th>
                <th scope="col" class="py-1.5 pl-4 font-medium text-right">Net</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in current.bridge" :key="row.category" class="border-t border-surface-800">
                <th scope="row" class="py-1.5 pr-4 font-normal text-left">{{ categoryLabels[row.category] }}</th>
                <td class="py-1.5 px-4 text-right">{{ row.deals }}</td>
                <td class="py-1.5 px-4 text-right hidden sm:table-cell">{{ row.added ? signedMoney(row.added, current.currency) : '' }}</td>
                <td class="py-1.5 px-4 text-right hidden sm:table-cell">{{ row.removed ? signedMoney(row.removed, current.currency) : '' }}</td>
                <td class="py-1.5 pl-4 text-right text-surface-50">{{ signedMoney(row.net, current.currency) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p v-if="gaps.length" class="mt-3 text-sm text-amber-300">
          Missing data: {{ gaps.join(', ') }}. A deal with no amount or no projected close adds nothing to these totals.
        </p>
      </section>

      <section aria-labelledby="deals">
        <h2 id="deals" class="text-lg font-semibold text-surface-50">Deals</h2>
        <div class="mt-3 flex flex-wrap items-center justify-between gap-3">
          <div class="flex flex-wrap gap-2" role="group" aria-label="Deal list">
            <button
              v-for="item in lists"
              :key="item.key"
              type="button"
              class="px-3 py-1.5 rounded-md text-sm border"
              :class="list === item.key ? 'border-accent-500 bg-accent-500/20 text-accent-300' : 'border-surface-700 text-surface-300 hover:bg-surface-800'"
              :aria-pressed="list === item.key"
              @click="list = item.key"
            >
              {{ item.label }}
            </button>
          </div>
          <label class="flex items-center gap-2 text-sm">
            <span class="text-surface-400">Owner</span>
            <select v-model="owner" :class="select">
              <option value="">All owners</option>
              <option v-for="name in owners" :key="name">{{ name }}</option>
            </select>
          </label>
        </div>

        <ChangeTable
          v-if="rows.length"
          class="mt-3"
          :rows="rows"
          :currency="current.currency"
          :verdicts="report.verdicts"
          :saving="verdict.isPending.value"
          @verdict="saveVerdict"
        />
        <p v-else class="mt-3 border border-surface-800 rounded-lg p-4">
          {{ owner ? `Nothing in this list belongs to ${owner}.` : 'Nothing to show in this list.' }}
        </p>

        <p v-if="verdict.error.value" role="alert" class="mt-3 text-amber-300">
          Your answer was not saved. {{ errorText(verdict.error.value) }}
        </p>
        <p v-if="tallies.review.answered || tallies.largest.answered" class="mt-3 text-sm text-surface-300">
          Worth discussing so far: {{ tallies.review.yes }} of {{ tallies.review.answered }} answered in Review first,
          {{ tallies.largest.yes }} of {{ tallies.largest.answered }} in Largest open deals.
        </p>
      </section>
    </template>
  </div>
</template>
