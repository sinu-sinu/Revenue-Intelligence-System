<script setup lang="ts">
import { computed } from 'vue'
import { RouterLink, useRoute } from 'vue-router'
import { ArrowLeftIcon } from '@heroicons/vue/20/solid'
import DealDetail from '@/components/deals/DealDetail.vue'
import Notice from '@/components/layout/Notice.vue'
import PageBand from '@/components/layout/PageBand.vue'
import { useDeal } from '@/composables/useDeals'
import { errorText } from '@/format'

const route = useRoute()
const { data: deal, error } = useDeal(computed(() => route.params.id as string))

// Set when the reader came from the list, so its filters survive the trip back.
const back = computed(() => {
  const previous = window.history.state?.back
  return typeof previous === 'string' && previous.startsWith('/risk') ? previous : '/risk'
})
</script>

<template>
  <PageBand>
    <template #title>{{ deal ? (deal.account === 'Unknown' ? 'No account' : deal.account) : 'Deal' }}</template>
    <p v-if="deal" class="mt-3 text-band-soft">
      {{ deal.product }}, owned by {{ deal.sales_agent }}. Deal {{ deal.opportunity_id }}, stage {{ deal.deal_stage }}.
    </p>
    <RouterLink :to="back" class="mt-5 inline-flex items-center gap-1.5 text-sm text-band-soft hover:text-band-text">
      <ArrowLeftIcon class="h-4 w-4" aria-hidden="true" />All scored deals
    </RouterLink>
  </PageBand>
  <div class="mx-auto max-w-page px-2 pb-16 pt-6 sm:px-8">
    <Notice v-if="error" role="alert" class="sheet p-5">{{ errorText(error) }}</Notice>
    <DealDetail v-else-if="deal" :deal="deal" />
    <p v-else class="px-2 text-ink-soft">Loading deal</p>
  </div>
</template>
