<script setup lang="ts">
import { ExclamationTriangleIcon } from '@heroicons/vue/20/solid'
</script>

<template>
  <div class="flex gap-2.5 text-sm">
    <ExclamationTriangleIcon class="mt-px h-4 w-4 flex-shrink-0" aria-hidden="true" />
    <div class="min-w-0"><slot /></div>
  </div>
</template>
