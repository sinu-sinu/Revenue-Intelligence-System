import { keepPreviousData, useQuery } from '@tanstack/vue-query'
import { computed, type Ref } from 'vue'
import { getDeal, getDeals, getHealth, getModel, predict } from '@/api/client'
import type { DealFilters, Facts } from '@/api/types'

// These change only when another dataset is chosen, which refreshes every query.
const staleTime = Infinity

export function useDeals(filters: Ref<DealFilters & { limit: number; offset: number }>) {
  return useQuery({
    queryKey: ['deals', filters],
    queryFn: () => getDeals(filters.value),
    placeholderData: keepPreviousData,
    staleTime,
    retry: false,
  })
}

export function useDeal(id: Ref<string>) {
  return useQuery({
    queryKey: ['deal', id],
    queryFn: () => getDeal(id.value),
    staleTime,
    retry: false,
    enabled: computed(() => !!id.value),
  })
}

export function useModel() {
  return useQuery({ queryKey: ['model'], queryFn: getModel, staleTime })
}

export function usePrediction(facts: Ref<Facts | null>) {
  return useQuery({
    queryKey: ['prediction', facts],
    queryFn: () => predict(facts.value!),
    enabled: computed(() => !!facts.value),
    placeholderData: keepPreviousData,
    retry: false,
    staleTime,
  })
}

export function useHealth() {
  return useQuery({ queryKey: ['health'], queryFn: getHealth })
}
