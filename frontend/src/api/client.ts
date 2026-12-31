import axios from 'axios'
import type {
  ChangeReport,
  ChangesRequest,
  Dataset,
  DealDetail,
  DealFilters,
  DealListResponse,
  Facts,
  Health,
  Inspection,
  LearnRequest,
  LearnResult,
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
  const params = { ...filters, won: filters.won || undefined }
  const { data } = await api.get<DealListResponse>('/deals', { params })
  return data
}

export async function getDeal(id: string): Promise<DealDetail> {
  const { data } = await api.get<DealDetail>(`/deals/${encodeURIComponent(id)}`)
  return data
}

export async function getModel(): Promise<ModelReport> {
  const { data } = await api.get<ModelReport>('/model')
  return data
}

export async function predict(facts: Facts): Promise<Prediction> {
  const { data } = await api.post<Prediction>('/model/predict', { facts })
  return data
}

// Datasets API
export async function getDatasets(): Promise<Dataset[]> {
  const { data } = await api.get<Dataset[]>('/datasets')
  return data
}

export async function inspectFile(file: File): Promise<Inspection> {
  const { data } = await api.post<Inspection>('/datasets/inspect', file, { headers: { 'Content-Type': 'text/csv' } })
  return data
}

export async function learn(request: LearnRequest): Promise<LearnResult> {
  const { data } = await api.post<LearnResult>('/datasets', request)
  return data
}

export async function discardUpload(): Promise<void> {
  await api.delete('/datasets/draft')
}

export async function activateDataset(id: string): Promise<Dataset[]> {
  const { data } = await api.put<Dataset[]>('/datasets/active', { id })
  return data
}

export async function renameDataset(id: string, name: string): Promise<Dataset[]> {
  const { data } = await api.patch<Dataset[]>(`/datasets/${id}`, { name })
  return data
}

export async function deleteDataset(id: string): Promise<Dataset[]> {
  const { data } = await api.delete<Dataset[]>(`/datasets/${id}`)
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
