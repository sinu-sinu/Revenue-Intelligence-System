import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/vue-query'
import type { Ref } from 'vue'
import { getChanges, getSnapshots, importSnapshot, setVerdict } from '@/api/client'
import type { ChangeReport, ChangesRequest } from '@/api/types'

export function useSnapshots() {
  return useQuery({ queryKey: ['snapshots'], queryFn: getSnapshots })
}

export function useChanges(request: Ref<ChangesRequest>, enabled: Ref<boolean>) {
  return useQuery({
    queryKey: ['changes', request],
    queryFn: () => getChanges(request.value),
    enabled,
    // The server answers 4xx for a bad period. Asking again will not help.
    retry: false,
    placeholderData: keepPreviousData,
  })
}

export function useImport() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: importSnapshot,
    onSuccess: async () => {
      await client.invalidateQueries({ queryKey: ['snapshots'] })
      await client.invalidateQueries({ queryKey: ['changes'] })
    },
  })
}

export function useVerdict() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: setVerdict,
    onSuccess: (verdicts, sent) => {
      client.setQueriesData<ChangeReport>({ queryKey: ['changes'] }, (report) =>
        report && report.earlier.id === sent.earlier && report.later.id === sent.later
          ? { ...report, verdicts }
          : report,
      )
    },
  })
}
