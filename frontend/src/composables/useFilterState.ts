import { computed, reactive, watch } from 'vue'
import { useRoute, useRouter, type LocationQueryValue } from 'vue-router'
import type { DealFilters } from '@/api/types'

const defaults = (): DealFilters => ({
  product: [], region: [], channel: [], min_chance: 0, max_chance: 100, sort_by: 'win_chance', sort_order: 'desc',
})

/** Deal filters, kept in the address so a link or the back button restores them. */
export function useFilterState() {
  const route = useRoute()
  const router = useRouter()
  const many = (value: LocationQueryValue | LocationQueryValue[]) => [value].flat().filter((v): v is string => !!v)

  const { product, region, channel, min_chance, max_chance, sort_by, sort_order } = route.query
  const start = defaults()
  const filters = reactive<DealFilters>({
    product: many(product),
    region: many(region),
    channel: many(channel),
    min_chance: Number(min_chance) || start.min_chance,
    max_chance: Number(max_chance) || start.max_chance,
    sort_by: many(sort_by)[0] ?? start.sort_by,
    sort_order: sort_order === 'asc' ? 'asc' : 'desc',
  })

  watch(filters, (now) => {
    const query = Object.fromEntries(
      Object.entries(now)
        .filter(([key, value]) => String(value) !== String(defaults()[key as keyof DealFilters]))
        .map(([key, value]) => [key, Array.isArray(value) ? value : String(value)]),
    )
    router.replace({ query })
  })

  const isFiltered = computed(() => {
    const { sort_by: _by, sort_order: _order, ...narrowing } = filters
    return Object.entries(narrowing).some(([key, value]) => String(value) !== String(start[key as keyof DealFilters]))
  })
  const reset = () => Object.assign(filters, defaults())

  return { filters, isFiltered, reset }
}
