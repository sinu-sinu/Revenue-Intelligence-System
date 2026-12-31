<script setup lang="ts">
import { computed } from 'vue'
import { RouterLink, useRoute } from 'vue-router'
import { ArrowLeftIcon } from '@heroicons/vue/20/solid'
import Notice from '@/components/layout/Notice.vue'
import PageBand from '@/components/layout/PageBand.vue'
import Reasons from '@/components/model/Reasons.vue'
import { useDeal } from '@/composables/useDeals'
import { errorText, percent } from '@/format'

const route = useRoute()
const { data: deal, error } = useDeal(computed(() => route.params.id as string))

// Set when the reader came from the list, so its filters survive the trip back.
const back = computed(() => {
  const previous = window.history.state?.back
  return typeof previous === 'string' && previous.startsWith('/deals?') ? previous : '/deals'
})
</script>

<template>
  <PageBand>
    <template #title>
      {{ deal ? `The model gave this deal ${percent(deal.win_chance)}, and it was ${deal.won ? 'won' : 'lost'}` : 'Deal' }}
    </template>
    <p v-if="deal" class="mt-3 max-w-prose text-band-soft">
      Deal {{ deal.opportunity_id }} was not used in training. One deal cannot show whether the model is right.
      <RouterLink to="/model" class="underline underline-offset-2 hover:text-band-text">See all test results</RouterLink>
    </p>
    <RouterLink :to="back" class="mt-5 inline-flex items-center gap-1.5 text-sm text-band-soft hover:text-band-text">
      <ArrowLeftIcon class="h-4 w-4" aria-hidden="true" />All test deals
    </RouterLink>
  </PageBand>
  <div class="mx-auto max-w-page px-2 pb-16 pt-6 sm:px-8">
    <Notice v-if="error" role="alert" class="sheet p-5">{{ errorText(error) }}</Notice>
    <section v-else-if="deal" class="sheet p-4 sm:p-6">
      <div class="max-w-2xl">
        <h2>What moved the chance</h2>
        <p class="mb-3 text-sm text-ink-soft">Percentage points each fact added or took away</p>
        <Reasons :reasons="deal.reasons" />
      </div>
    </section>
    <p v-else class="px-2 text-ink-soft">Loading deal</p>
  </div>
</template>
