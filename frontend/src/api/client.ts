import axios from 'axios'
import type {
  ChangeReport,
  ChangesRequest,
  DealDetail,
  DealFacts,
  DealFilters,
  DealListResponse,
  Health,
  ModelOptions,
  ModelReport,
  Prediction,
  Snapshot,
  VerdictRequest,
} from './types'

const api = axios.create({
  baseURL: '/api',
  headers: {
    'Content-Type': 'application/json',
  },
})

// Win model API
export async function getDeals(filters: DealFilters & { limit: number; offset: number }): Promise<DealListResponse> {
  // Repeated keys (region=A&region=B), which is how the API reads a list.
  const { data } = await api.get<DealListResponse>('/deals', { params: filters, paramsSerializer: { indexes: null } })
  return data
}

export async function getDeal(id: string): Promise<DealDetail> {
  const { data } = await api.get<DealDetail>(`/deals/${id}`)
  return data
}

export async function getModel(): Promise<ModelReport> {
  const { data } = await api.get<ModelReport>('/model')
  return data
}

export async function getModelOptions(): Promise<ModelOptions> {
  const { data } = await api.get<ModelOptions>('/model/options')
  return data
}

export async function predict(deal: DealFacts): Promise<Prediction> {
  const { data } = await api.post<Prediction>('/model/predict', deal)
  return data
}

// Pipeline changes API
export async function getSnapshots(): Promise<Snapshot[]> {
  const { data } = await api.get<Snapshot[]>('/snapshots')
  return data
}

export async function importSnapshot(file: File): Promise<{ snapshot: Snapshot; created: boolean }> {
  const { data } = await api.post('/snapshots', file, { headers: { 'Content-Type': 'text/csv' } })
  return data
}

export async function getChanges(params: ChangesRequest): Promise<ChangeReport> {
  const { data } = await api.get<ChangeReport>('/changes', { params })
  return data
}

export async function setVerdict(verdict: VerdictRequest): Promise<Record<string, boolean>> {
  const { data } = await api.put<Record<string, boolean>>('/changes/verdict', verdict)
  return data
}

export async function getHealth(): Promise<Health> {
  const { data } = await api.get<Health>('/health')
  return data
}

export default api
