<script setup lang="ts">
import { computed } from 'vue'
import MetricCard from '@/components/common/MetricCard.vue'
import RiskBadge from '@/components/common/RiskBadge.vue'
import type { DealDetail } from '@/api/types'
import { money } from '@/format'

const props = defineProps<{ deal: DealDetail }>()

const question = computed(() => {
  const { risk_category, win_probability } = props.deal
  if (risk_category === 'Critical' || win_probability < 0.3) return 'When did the buyer last confirm a next step?'
  if (risk_category === 'High') return 'What could delay the decision, and who can help?'
  if (risk_category === 'Medium') return 'Does the expected close date still hold?'
  return null
})
// The generator adds this placeholder when no rule fired.
const drivers = computed(() => props.deal.risk_drivers.filter((d) => d.detail !== 'No significant risk factors'))
</script>

<template>
  <div class="sheet grid gap-x-14 gap-y-8 p-6 lg:grid-cols-2">
    <dl class="grid grid-cols-2 content-start gap-x-6 gap-y-5">
      <div>
        <dt class="text-sm text-ink-soft">Rule-based score</dt>
        <dd class="mt-0.5 flex items-baseline gap-3">
          <span class="text-lg font-semibold">{{ deal.risk_score }}</span>
          <RiskBadge :category="deal.risk_category" class="text-sm" />
        </dd>
      </div>
      <MetricCard label="List price" :value="money(deal.product_sales_price, 'USD')" />
      <MetricCard label="Simulated win chance" :value="`${(deal.win_probability * 100).toFixed(0)}%`" />
      <MetricCard
        label="Simulated days to close"
        :value="String(deal.predicted_close_days)"
        :note="`Range ${deal.predicted_close_range[0]} to ${deal.predicted_close_range[1]}`"
      />
      <MetricCard label="Days in stage" :value="String(deal.days_in_stage)" :note="deal.deal_stage" />
    </dl>

    <div class="space-y-7">
      <section v-if="question">
        <h2>Question for {{ deal.sales_agent }}</h2>
        <p class="mt-1">{{ question }}</p>
      </section>
      <section>
        <h2>Rules that raised the score</h2>
        <ul v-if="drivers.length" class="mt-1 text-sm">
          <li v-for="driver in drivers" :key="driver.driver" class="border-b border-line py-2.5">
            <span class="font-semibold">{{ driver.driver }}</span>
            <span class="block text-ink-soft">{{ driver.detail }}</span>
          </li>
        </ul>
        <p v-else class="mt-1 text-sm text-ink-soft">No rule stood out. The score comes from win chance, age and price together.</p>
      </section>
    </div>
  </div>
</template>
