<script setup lang="ts">
import { computed } from 'vue'
import { RouterLink, RouterView, useRoute } from 'vue-router'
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

function linkClass(path: string) {
  const active = path === '/' ? route.path === '/' : route.path.startsWith(path)
    || (path === '/risk' && route.path.startsWith('/deals'))
  return [
    'px-3 py-1.5 rounded-md text-sm',
    active ? 'bg-accent-500/15 text-accent-300 font-medium' : 'text-surface-300 hover:text-surface-50 hover:bg-surface-800',
  ]
}
</script>

<template>
  <a href="#main" class="sr-only focus:not-sr-only focus:absolute focus:z-50 focus:p-3 focus:bg-surface-900">Skip to content</a>
  <header class="border-b border-surface-800 bg-surface-900">
    <div class="max-w-6xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center gap-x-8 gap-y-2">
      <RouterLink to="/" class="font-semibold text-surface-50">Revenue Intelligence</RouterLink>
      <nav aria-label="Main" class="flex flex-wrap items-center gap-1">
        <RouterLink to="/" :class="linkClass('/')">Pipeline changes</RouterLink>
        <span class="ml-3 mr-2 pl-4 border-l border-surface-700 text-sm text-surface-400">Sandbox</span>
        <RouterLink v-for="item in sandbox" :key="item.path" :to="item.path" :class="linkClass(item.path)">
          {{ item.label }}
        </RouterLink>
      </nav>
    </div>
  </header>

  <main id="main" class="max-w-6xl mx-auto px-4 sm:px-6 py-6">
    <div v-if="inSandbox" class="border border-amber-500/40 rounded-lg px-4 py-3 mb-6 text-sm">
      <p class="text-amber-200">
        Simulated scores on 2016–2017 sample deals. Do not use them to commit revenue or judge a rep.
      </p>
      <p v-if="demo && (demo.state === 'missing' || demo.state === 'malformed' || demo.state === 'empty')" role="alert" class="mt-1">
        {{ demo.message }}
      </p>
      <p v-else-if="demo?.generated_at" class="mt-1 text-surface-300">
        {{ demo.rows.toLocaleString('en-US') }} deals, scored {{ day(demo.generated_at) }}.
      </p>
    </div>
    <RouterView />
  </main>
</template>
