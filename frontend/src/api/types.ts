// Win model types
export interface DealFacts {
  product: string
  region: string
  channel: string
  competitor: string
  amount: number
  /** 0 is none, 4 is the highest band. */
  client_history_band: number
}

export interface DealSummary extends DealFacts {
  opportunity_id: string
  win_chance: number
  won: boolean
}

export interface Reason {
  feature: keyof DealFacts
  label: string
  value: string | number
  points: number
}

export interface DealDetail extends DealSummary {
  reasons: Reason[]
}

export interface DealFilters {
  product: string[]
  region: string[]
  channel: string[]
  min_chance: number
  max_chance: number
  sort_by: string
  sort_order: 'asc' | 'desc'
}

export interface DealListResponse {
  deals: DealSummary[]
  total: number
  limit: number
  offset: number
  amount: number
  expected_wins: number
  actual_wins: number
}

export interface Prediction {
  win_chance: number
  average: number
  reasons: Reason[]
}

export type ModelOptions = Record<'product' | 'region' | 'channel' | 'competitor', string[]>

export interface Score {
  auc: number
  brier: number
  top_tenth_win_rate: number
}

export interface ModelReport {
  trained_at: string
  deals: Record<'train' | 'calibrate' | 'test', number>
  test_win_rate: number
  average_prediction: number
  model: Score
  baselines: Record<string, Score>
  without_past_purchases: Score
  tenths: { tenth: number; deals: number; predicted: number; won: number }[]
  left_out: string[]
}

// Pipeline changes
export const categoryLabels = {
  added: 'Added',
  pushed: 'Pushed later',
  pulled_in: 'Pulled in',
  resized: 'Resized',
  won: 'Won',
  lost: 'Lost',
  outcome_changed: 'Closed outcome changed',
  missing: 'No longer listed',
  unexplained: 'Unexplained',
} as const

export type ChangeCategory = keyof typeof categoryLabels

export interface Snapshot {
  id: string
  as_of: string
  imported_at: string
  rows: number
  sample: boolean
}

export interface DealSide {
  owner: string
  currency: string
  amount: number | null
  projected_close: string | null
  stage: string
  outcome: 'open' | 'won' | 'lost'
}

export interface DealChange {
  opportunity_id: string
  account: string
  owner: string
  categories: ChangeCategory[]
  period_effect: number
  before: DealSide | null
  after: DealSide | null
  evidence: string[]
  question: string | null
}

export interface BridgeRow {
  category: ChangeCategory
  deals: number
  added: number
  removed: number
  net: number
}

export interface CurrencyChanges {
  currency: string
  opening: number
  closing: number
  reconciled: boolean
  bridge: BridgeRow[]
  review: DealChange[]
  largest: DealChange[]
  changes: DealChange[]
  data_gaps: { amount: number; projected_close: number; owner: number }
}

export interface ChangeReport {
  earlier: Snapshot
  later: Snapshot
  period_start: string
  period_end: string
  currencies: CurrencyChanges[]
  verdicts: Record<string, boolean>
}

export interface ChangesRequest {
  earlier?: string
  later?: string
  start?: string
  end?: string
}

export interface VerdictRequest {
  earlier: string
  later: string
  opportunity_id: string
  worth_discussing: boolean | null
}

export interface Health {
  status: string
  win_model: {
    state: 'ok' | 'empty' | 'missing' | 'malformed'
    message: string
    source: string
    rows: number
    generated_at: string | null
  }
}
