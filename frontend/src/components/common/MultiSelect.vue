<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref } from 'vue'
import { CheckIcon } from '@heroicons/vue/20/solid'

const props = defineProps<{ options: string[]; label: string; placeholder: string }>()
const selected = defineModel<string[]>({ required: true })

const isOpen = ref(false)
const search = ref('')
const root = ref<HTMLDivElement>()
const trigger = ref<HTMLButtonElement>()
const searchBox = ref<HTMLInputElement>()

const searchable = computed(() => props.options.length > 10)
const shown = computed(() =>
  props.options.filter((o) => o.toLowerCase().includes(search.value.trim().toLowerCase())),
)
const summary = computed(() => {
  if (!selected.value.length) return props.placeholder
  return selected.value.length < 3 ? selected.value.join(', ') : `${selected.value.length} selected`
})

async function toggleMenu() {
  isOpen.value = !isOpen.value
  search.value = ''
  await nextTick()
  if (isOpen.value) searchBox.value?.focus()
}
function toggle(option: string) {
  selected.value = selected.value.includes(option)
    ? selected.value.filter((o) => o !== option)
    : [...selected.value, option]
}
function close() {
  if (!isOpen.value) return
  isOpen.value = false
  trigger.value?.focus()
}
// Tabbing out closes the menu. A null target means the window lost focus, or a click
// landed on something that cannot take focus. onOutsideClick covers clicks.
function onFocusOut(event: FocusEvent) {
  const next = event.relatedTarget as Node | null
  if (next && !root.value?.contains(next)) isOpen.value = false
}
function onOutsideClick(event: MouseEvent) {
  if (!root.value?.contains(event.target as Node)) isOpen.value = false
}
onMounted(() => document.addEventListener('click', onOutsideClick))
onUnmounted(() => document.removeEventListener('click', onOutsideClick))
</script>

<template>
  <div ref="root" class="relative" @keydown.esc="close" @focusout="onFocusOut">
    <span class="mb-1 block text-sm text-ink-soft">{{ label }}</span>
    <button
      ref="trigger"
      type="button"
      class="field flex w-full items-center justify-between gap-2 text-left"
      :aria-label="`${label}: ${summary}`"
      :aria-expanded="isOpen"
      @click="toggleMenu"
    >
      <span class="truncate" :class="!selected.length && 'text-ink-soft'">{{ summary }}</span>
      <svg viewBox="0 0 24 24" class="h-4 w-4 flex-shrink-0 text-control" fill="none" stroke="currentColor" stroke-width="2.5" aria-hidden="true"><path d="M6 9l6 6 6-6" /></svg>
    </button>

    <div v-if="isOpen" class="absolute z-20 mt-1 w-full min-w-[14rem] rounded-control border border-control bg-paper p-1 shadow-[0_8px_24px_rgb(var(--ink)/0.16)]">
      <input v-if="searchable" ref="searchBox" v-model="search" type="search" class="field mb-1 w-full" :aria-label="`Search ${label.toLowerCase()}`" placeholder="Search" />
      <div class="max-h-60 overflow-y-auto">
        <button
          v-for="option in shown"
          :key="option"
          type="button"
          class="flex w-full items-center gap-2 rounded-[3px] px-2 py-1.5 text-left text-sm hover:bg-tint"
          :aria-pressed="selected.includes(option)"
          @click="toggle(option)"
        >
          <CheckIcon class="h-4 w-4 flex-shrink-0" :class="!selected.includes(option) && 'invisible'" aria-hidden="true" />
          <span class="truncate">{{ option }}</span>
        </button>
        <p v-if="!shown.length" class="px-2 py-1.5 text-sm text-ink-soft">No match for "{{ search }}"</p>
      </div>
      <button v-if="selected.length" type="button" class="mt-1 w-full rounded-[3px] border-t border-line px-2 py-1.5 text-left text-sm hover:bg-tint" @click="selected = []">
        Clear {{ label.toLowerCase() }}
      </button>
    </div>
  </div>
</template>
