import { computed, reactive, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import type { DealFilters } from '@/api/types'

const defaults = (): DealFilters => ({ min_chance: 0, max_chance: 100, won: '', sort_by: 'win_chance', sort_order: 'desc' })

/** Deal filters, kept in the address so a link or the back button restores them. */
export function useFilterState() {
  const route = useRoute()
  const router = useRouter()

  const { min_chance, max_chance, won, sort_by, sort_order } = route.query
  const start = defaults()
  const filters = reactive<DealFilters>({
    min_chance: Number(min_chance) || start.min_chance,
    max_chance: Number(max_chance) || start.max_chance,
    won: won === 'true' || won === 'false' ? won : '',
    sort_by: typeof sort_by === 'string' ? sort_by : start.sort_by,
    sort_order: sort_order === 'asc' ? 'asc' : 'desc',
  })

  watch(filters, (now) => {
    const query = Object.fromEntries(
      Object.entries(now)
        .filter(([key, value]) => value !== start[key as keyof DealFilters])
        .map(([key, value]) => [key, String(value)]),
    )
    router.replace({ query })
  })

  const isFiltered = computed(() => filters.min_chance !== 0 || filters.max_chance !== 100 || filters.won !== '')
  const reset = () => Object.assign(filters, defaults())

  return { filters, isFiltered, reset }
}
