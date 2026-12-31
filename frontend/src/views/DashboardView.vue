<script setup lang="ts">
import { computed } from 'vue'
import { RouterLink } from 'vue-router'
import MetricCard from '@/components/common/MetricCard.vue'
import Notice from '@/components/layout/Notice.vue'
import PageBand from '@/components/layout/PageBand.vue'
import { useSummary } from '@/composables/useDeals'
import { errorText, money } from '@/format'

const { data: summary, error } = useSummary()
const count = (n: number) => n.toLocaleString('en-US')

// One hue, darkest for the highest level.
const shade = { Critical: 'bg-band-text', High: 'bg-band-soft', Medium: 'bg-band-line', Low: 'bg-band-raised' }
const levels = computed(() =>
  (Object.keys(shade) as (keyof typeof shade)[]).map((name) => ({
    name,
    shade: shade[name],
    deals: summary.value?.risk_distribution[name] ?? 0,
  })),
)
</script>

<template>
  <PageBand>
    <template #title>
      <template v-if="summary?.total_deals">
        {{ count(summary.high_risk_count) }} of {{ count(summary.total_deals) }} sample deals score High or Critical
      </template>
      <template v-else>Sandbox overview</template>
    </template>
    <p v-if="summary" class="mt-3 max-w-prose text-band-soft">
      The rules flag nearly everything, so the scores cannot rank a call list.
    </p>
    <template v-if="summary?.total_deals" #aside>
      <div class="flex h-10 gap-0.5 overflow-hidden rounded-[2px] lg:mt-2" aria-hidden="true">
        <RouterLink
          v-for="level in levels.filter((l) => l.deals)"
          :key="level.name"
          :to="{ path: '/risk', query: { risk_category: level.name } }"
          tabindex="-1"
          :title="`${level.name}: ${count(level.deals)} deals`"
          :class="level.shade"
          :style="{ flexGrow: level.deals, flexBasis: '2px' }"
        />
      </div>
      <ul class="mt-4 grid grid-cols-2 gap-x-6 gap-y-3 text-sm sm:grid-cols-4">
        <li v-for="level in levels" :key="level.name">
          <RouterLink :to="{ path: '/risk', query: { risk_category: level.name } }" class="group block">
            <span class="flex items-center gap-2 text-band-soft">
              <span class="h-3 w-3 rounded-[2px] border border-band-line" :class="level.shade" aria-hidden="true" />
              <span class="group-hover:underline">{{ level.name }}</span>
            </span>
            <span class="text-lg font-semibold">{{ count(level.deals) }}</span>
          </RouterLink>
        </li>
      </ul>
    </template>
  </PageBand>

  <div class="mx-auto max-w-page px-2 pb-16 pt-6 sm:px-8">
    <Notice v-if="error" role="alert" class="sheet p-5">{{ errorText(error) }}</Notice>
    <div v-else-if="summary" class="sheet grid gap-x-14 gap-y-8 p-6 lg:grid-cols-2">
      <dl class="grid grid-cols-2 content-start gap-x-6 gap-y-5">
        <MetricCard label="Whole pipeline at list price" :value="money(summary.total_list_value, 'USD')" />
        <MetricCard label="Scoring above 50" :value="money(summary.at_risk_revenue, 'USD')" />
        <MetricCard label="Average simulated win chance" :value="`${(summary.avg_win_probability * 100).toFixed(0)}%`" />
        <MetricCard label="Engaging deals" :value="count(summary.total_deals)" />
      </dl>
      <div>
        <h2>How a score is built</h2>
        <table class="mt-2 w-full text-sm">
          <tbody>
            <tr class="border-b border-line"><th scope="row" class="py-2 font-normal">Low simulated win chance</th><td class="py-2 text-right">up to 50 points</td></tr>
            <tr class="border-b border-line"><th scope="row" class="py-2 font-normal">Days since engagement</th><td class="py-2 text-right">up to 30 points</td></tr>
            <tr class="border-b border-line"><th scope="row" class="py-2 font-normal">List price</th><td class="py-2 text-right">up to 20 points</td></tr>
          </tbody>
        </table>
        <p class="mt-3 text-sm text-ink-soft">
          Age and price also feed the win chance, so an old, expensive deal is counted twice.
        </p>
      </div>
    </div>
  </div>
</template>
