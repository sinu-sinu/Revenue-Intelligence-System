import { keepPreviousData, useQuery } from '@tanstack/vue-query'
import { computed, type Ref } from 'vue'
import { getDeal, getDeals, getHealth, getModel, getModelOptions, predict } from '@/api/client'
import type { DealFacts, DealFilters } from '@/api/types'

// The model and its test deals change only when someone trains again.
const staleTime = Infinity

export function useDeals(filters: Ref<DealFilters & { limit: number; offset: number }>) {
  return useQuery({
    queryKey: ['deals', filters],
    queryFn: () => getDeals(filters.value),
    placeholderData: keepPreviousData,
    staleTime,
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

export function useModelOptions() {
  return useQuery({ queryKey: ['model-options'], queryFn: getModelOptions, staleTime })
}

export function usePrediction(deal: Ref<DealFacts | null>) {
  return useQuery({
    queryKey: ['prediction', deal],
    queryFn: () => predict(deal.value!),
    enabled: computed(() => !!deal.value),
    placeholderData: keepPreviousData,
    retry: false,
    staleTime,
  })
}

export function useHealth() {
  return useQuery({ queryKey: ['health'], queryFn: getHealth })
}
