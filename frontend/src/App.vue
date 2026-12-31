<script setup lang="ts">
import { computed } from 'vue'
import { RouterLink, RouterView, useRoute } from 'vue-router'
import Notice from '@/components/layout/Notice.vue'
import { useHealth } from '@/composables/useDeals'
import { day } from '@/format'

const route = useRoute()
const { data: health } = useHealth()

const sandbox = [
  { path: '/sandbox', label: 'Overview' },
  { path: '/risk', label: 'Scored deals' },
  { path: '/forecast', label: 'Forecast' },
]
const inSandbox = computed(() => route.path !== '/')
const demo = computed(() => health.value?.demo_data)

function isActive(path: string) {
  return route.path === path || (path === '/risk' && route.path.startsWith('/deals'))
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
      <nav aria-label="Main" class="flex basis-full items-center justify-between gap-4 md:flex-1 md:basis-0 md:gap-6">
        <RouterLink to="/" :class="[tab, isActive('/') ? on : off]" class="whitespace-nowrap"><span class="hidden md:inline">Pipeline changes</span><span class="md:hidden">Changes</span></RouterLink>
        <div role="group" aria-label="Sandbox" class="flex items-center gap-4 border-l border-band-line pl-4 md:gap-6 md:border-0 md:pl-0">
          <span class="hidden text-sm text-band-soft md:inline" aria-hidden="true">Sandbox:</span>
          <RouterLink
            v-for="item in sandbox"
            :key="item.path"
            :to="item.path"
            :class="[tab, isActive(item.path) ? on : off]"
            class="whitespace-nowrap"
          >
            {{ item.label }}
          </RouterLink>
        </div>
      </nav>
    </div>
    </div>
    <div v-if="inSandbox" class="bg-band-raised">
      <Notice class="mx-auto max-w-page px-4 py-2.5 sm:px-8">
        <p>
          Simulated scores on 2016–2017 sample deals. Do not use them to commit revenue or judge a rep.
          <span v-if="demo?.generated_at" class="text-band-soft">
            {{ demo.rows.toLocaleString('en-US') }} deals, scored {{ day(demo.generated_at) }}.
          </span>
        </p>
        <p v-if="demo && ['missing', 'malformed', 'empty'].includes(demo.state)" role="alert" class="font-semibold">
          {{ demo.message }}
        </p>
      </Notice>
    </div>
  </header>

  <main id="main"><RouterView /></main>
</template>
