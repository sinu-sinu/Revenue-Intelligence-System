// Deal types
export interface RiskDriver {
  driver: string
  detail: string
  impact: string
  icon: string
}

export interface DealSummary {
  opportunity_id: string
  account: string
  sales_agent: string
  product: string
  deal_stage: string
  win_probability: number
  risk_score: number
  risk_category: 'Low' | 'Medium' | 'High' | 'Critical'
  product_sales_price: number
}

export interface DealDetail extends DealSummary {
  predicted_close_days: number
  predicted_close_range: [number, number]
  days_in_stage: number
  risk_drivers: RiskDriver[]
}

export interface DealFilters {
  account?: string[]
  sales_agent?: string[]
  product?: string[]
  risk_category?: string[]
  min_risk_score?: number
  max_risk_score?: number
  sort_by?: string
  sort_order?: 'asc' | 'desc'
  limit?: number
  offset?: number
}

export interface DealListResponse {
  deals: DealSummary[]
  total: number
  limit: number
  offset: number
  list_value: number
}

export interface SummaryStats {
  total_deals: number
  total_list_value: number
  at_risk_revenue: number
  high_risk_count: number
  avg_win_probability: number
  risk_distribution: Record<string, number>
}

export interface FilterOptions {
  accounts: string[]
  sales_agents: string[]
  products: string[]
  risk_categories: string[]
}

// Forecast types
export interface ForecastRequest {
  horizon_weeks?: number
  period?: 'week' | 'month'
  accounts?: string[]
  sales_agents?: string[]
  products?: string[]
}

export interface ForecastPeriod {
  period: string
  p10: number
  p50: number
  p90: number
}

export interface DealForecast {
  opportunity_id: string
  account: string
  product: string
  win_probability: number
  product_sales_price: number
  expected_value: number
  expected_close_days: number
}

export interface ForecastSummary {
  forecast_date: string
  horizon_days: number
  total_deals: number
  total_pipeline: number
  expected_revenue: number
  p10_forecast: number
  p50_forecast: number
  p90_forecast: number
  simulation_runs: number
}

export interface ForecastResponse {
  periods: ForecastPeriod[]
  deal_forecasts: DealForecast[]
  summary: ForecastSummary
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
  demo_data: {
    state: 'ok' | 'stale' | 'empty' | 'missing' | 'malformed'
    message: string
    source: string
    rows: number
    generated_at: string | null
  }
}
