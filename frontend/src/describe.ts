import type { DealChange, Reason } from '@/api/types'
import { money, shortDay } from '@/format'

const daysBetween = (a: string, b: string) => Math.round((Date.parse(b) - Date.parse(a)) / 86_400_000)

function phrase(category: string, { before, after }: DealChange): string {
  switch (category) {
    case 'pushed':
    case 'pulled_in': {
      const days = Math.abs(daysBetween(before!.projected_close!, after!.projected_close!))
      return `${category === 'pushed' ? 'Pushed' : 'Pulled in'} ${days} ${days === 1 ? 'day' : 'days'}`
    }
    case 'resized': {
      const change = after!.amount! - before!.amount!
      return `${change > 0 ? 'Raised' : 'Cut'} by ${money(Math.abs(change), after!.currency)}`
    }
    case 'outcome_changed':
      return `Was ${before!.outcome}, now ${after!.outcome}`
    case 'missing':
      return 'Not in the later export'
    case 'unexplained':
      if (before!.currency !== after!.currency) return 'Currency changed'
      if (!before!.projected_close !== !after!.projected_close) {
        return after!.projected_close ? 'Close date filled in' : 'Close date removed'
      }
      return after!.amount === null ? 'Amount removed' : 'Amount filled in'
    default:
      return { added: 'Added', won: 'Won', lost: 'Lost' }[category] ?? category
  }
}

/** "Pushed 45 days, cut by $3,500" */
export function whatChanged(row: DealChange): string {
  const parts = [...new Set(row.categories.map((c) => phrase(c, row)))]
  if (!parts.length) return 'No change'
  return parts.map((p, i) => (i ? p[0].toLowerCase() + p.slice(1) : p)).join(', ')
}

/** "31 Mar to 15 May", or the one date if it did not move. */
export function closeDates({ before, after }: DealChange): string {
  const from = before?.projected_close ?? null
  const to = after ? after.projected_close : from
  if (!before || from === to) return to ? `Due ${shortDay(to)}` : 'No close date'
  return `${from ? shortDay(from) : 'No date'} to ${to ? shortDay(to) : 'no date'}`
}

/** Purchases in the past two years. The source data gives bands without their limits. */
export const historyBands = ['None', 'Lowest band', 'Second band', 'Third band', 'Highest band']

export function factValue(feature: Reason['feature'], value: string | number): string {
  if (feature === 'client_history_band') return historyBands[Number(value)]
  return String(value)
}
