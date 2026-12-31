import { useMutation, useQuery, useQueryClient } from '@tanstack/vue-query'
import { computed } from 'vue'
import { activateDataset, deleteDataset, getDatasets, inspectFile, learn, renameDataset } from '@/api/client'

export function useDatasets() {
  const query = useQuery({ queryKey: ['datasets'], queryFn: getDatasets, staleTime: Infinity })
  return { ...query, active: computed(() => query.data.value?.find((d) => d.active)) }
}

export function useDatasetActions() {
  const client = useQueryClient()
  // Chances, reasons and test results all come from the active dataset.
  const onSuccess = () => client.invalidateQueries()
  return {
    inspect: useMutation({ mutationFn: inspectFile }),
    learn: useMutation({ mutationFn: learn, onSuccess }),
    activate: useMutation({ mutationFn: activateDataset, onSuccess }),
    rename: useMutation({ mutationFn: ({ id, name }: { id: string; name: string }) => renameDataset(id, name), onSuccess }),
    remove: useMutation({ mutationFn: deleteDataset, onSuccess }),
  }
}
