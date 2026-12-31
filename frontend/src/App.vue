<script setup lang="ts">
import { computed } from 'vue'
import { RouterLink, RouterView, useRoute } from 'vue-router'
import Notice from '@/components/layout/Notice.vue'
import { useDatasets } from '@/composables/useDatasets'
import { useHealth } from '@/composables/useDeals'

const route = useRoute()
const { data: health } = useHealth()
const { active } = useDatasets()

const pages = [
  { path: '/', label: 'What changed' },
  { path: '/deals', label: 'Win chance' },
]
const problem = computed(() =>
  health.value && health.value.win_model.state !== 'ok' ? health.value.win_model.message : '',
)

function isActive(path: string) {
  // Accuracy explains the win chances, so it sits under them.
  return route.path === path || (path === '/deals' && route.path.startsWith('/accuracy'))
}
const tab = 'flex h-11 items-center border-b-2 md:h-14 text-sm transition-colors duration-100'
const on = 'border-band-text text-band-text'
const off = 'border-transparent text-band-soft hover:text-band-text'
</script>

<template>
  <a href="#main" class="sr-only rounded-control bg-paper p-3 focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50">Skip to content</a>
  <header class="on-band bg-band text-band-text">
    <div class="border-b border-band-raised">
    <div class="mx-auto flex max-w-page flex-wrap items-center gap-x-8 px-4 sm:px-8">
      <RouterLink to="/" class="flex h-12 items-center gap-2.5 font-semibold md:h-14" style="font-stretch: 112%">
        <!-- Old date, new date, and the line between: the mark used on every deal. -->
        <svg width="26" height="12" viewBox="0 0 26 12" aria-hidden="true">
          <path d="M8 6h9" stroke="currentColor" stroke-width="2" />
          <circle cx="4.5" cy="6" r="3.5" fill="none" stroke="currentColor" stroke-width="1.75" />
          <circle cx="20.5" cy="6" r="4.5" fill="currentColor" />
        </svg>
        Revenue Intelligence
      </RouterLink>
      <nav aria-label="Main" class="flex basis-full items-center gap-6 md:flex-1 md:basis-0">
        <RouterLink
          v-for="page in pages"
          :key="page.path"
          :to="page.path"
          :class="[tab, isActive(page.path) ? on : off]"
          class="whitespace-nowrap"
        >
          {{ page.label }}
        </RouterLink>
        <RouterLink to="/data" :class="[tab, isActive('/data') ? on : off]" class="ml-auto min-w-0">
          <span class="truncate"><span class="hidden sm:inline">Learned from: </span><span class="sm:hidden">Data: </span>{{ active?.name ?? 'Data' }}</span>
        </RouterLink>
      </nav>
    </div>
    </div>
    <div v-if="problem || (active?.sample && route.path !== '/data')" class="bg-band-raised">
      <Notice class="mx-auto max-w-page px-4 py-2.5 sm:px-8">
        <p v-if="active?.sample && route.path !== '/data'">
          Win chances come from IBM’s public sample deals, not from yours. Do not use them to commit revenue.
          <RouterLink to="/data" class="whitespace-nowrap underline underline-offset-2">Use your own deals</RouterLink>
        </p>
        <p v-if="problem" role="alert" class="font-semibold">{{ problem }}</p>
      </Notice>
    </div>
  </header>

  <main id="main"><RouterView /></main>
</template>
