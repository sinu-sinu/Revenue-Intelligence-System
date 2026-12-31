// Win model types
export type Fact = string | number | null
export type Facts = Record<string, Fact>

export interface ModelField {
  key: string
  label: string
  type: 'choice' | 'number'
  ordered: boolean
  choices: string[]
  /** A number's ranges, lowest first. */
  names: string[]
  /** False if every deal it learned from had this fact. */
  blanks: boolean
}

export interface DealSummary {
  opportunity_id: string
  facts: Facts
  win_chance: number
  won: boolean
}

export interface Reason {
  feature: string
  label: string
  value: string
  points: number
}

export interface DealDetail extends DealSummary {
  reasons: Reason[]
}

export interface DealFilters {
  min_chance: number
  max_chance: number
  won: '' | 'true' | 'false'
  sort_by: string
  sort_order: 'asc' | 'desc'
}

export interface DealListResponse {
  deals: DealSummary[]
  total: number
  limit: number
  offset: number
  expected_wins: number
  actual_wins: number
}

export interface Prediction {
  win_chance: number
  average: number
  reasons: Reason[]
}

export interface Performance {
  auc: number
  brier: number
  top_tenth_win_rate: number
}

export interface Metrics {
  test_deals: number
  test_win_rate: number
  average_prediction: number
  model: Performance
  strongest: string
  strongest_alone: Performance
  without_strongest: Performance
  average_only: Performance
  tenths: { tenth: number; deals: number; predicted: number; won: number }[]
}

export interface ModelReport {
  id: string
  sample: boolean
  name: string
  currency: string
  trained_at: string
  fields: ModelField[]
  deals: Record<'train' | 'calibrate' | 'test', number>
  /** Null if nothing said which deals came first. */
  ordered_by: string | null
  /** A test deal close to the average chance. */
  example: Facts
  left_out: string[]
  notes: string[]
  metrics: Metrics
}

// Datasets the model can learn from
export interface Dataset {
  id: string
  name: string
  sample: boolean
  active: boolean
  problem: string | null
  trained_at: string | null
  closed_deals: number
  facts: string[]
  top_tenth_win_rate: number | null
  test_win_rate: number | null
}

export interface Column {
  name: string
  kind: 'choice' | 'number' | 'date' | 'blank'
  distinct: number
  blank: number
  examples: string[]
  /** Every value, if there are few enough to choose from. */
  values: string[]
  day_first: boolean | null
  ambiguous_dates: boolean
  tick: boolean
  why_not: string | null
}

export interface ColumnRoles {
  result: string | null
  won: string[]
  lost: string[]
  amount: string | null
  created: string | null
  deal_id: string | null
  facts: string[]
}

export interface Inspection {
  draft: string
  rows: number
  columns: Column[]
  guess: ColumnRoles
}

export interface LearnRequest extends ColumnRoles {
  draft: string
  name: string
  currency: string
  day_first: boolean | null
  keep: string[]
}

export interface LearnResult {
  status: 'ready' | 'review' | 'no_signal'
  id: string | null
  suspects: { key: string; label: string; why: string }[]
  skipped: { open: number; no_date: number; repeated: number }
  metrics: Metrics | null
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
  /** Only for deals still open. */
  win_chance: number | null
  reasons: Reason[]
  facts: Facts
  /** Why an open deal has no win chance. */
  no_chance: string | null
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
  /** Why none of these deals has a win chance. */
  no_chances: string | null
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
