export interface Period {
  start: string
  end: string
}

const iso = (year: number, month: number, date: number) =>
  new Date(Date.UTC(year, month, date)).toISOString().slice(0, 10)

export function quarter(year: number, index: number): Period {
  return { start: iso(year, index * 3, 1), end: iso(year, index * 3 + 3, 0) }
}

export function month(year: number, index: number): Period {
  return { start: iso(year, index, 1), end: iso(year, index + 1, 0) }
}

const long = (value: string, options: Intl.DateTimeFormatOptions) =>
  new Date(`${value}T00:00:00Z`).toLocaleDateString('en-GB', { ...options, timeZone: 'UTC' })

/** "Q1 2026", "March 2026" or the two dates. */
export function periodName({ start, end }: Period): string {
  const [year, m] = start.split('-').map(Number)
  if (m % 3 === 1 && quarter(year, (m - 1) / 3).end === end && start.endsWith('-01')) {
    return `Q${(m + 2) / 3} ${year}`
  }
  if (month(year, m - 1).start === start && month(year, m - 1).end === end) {
    return long(start, { month: 'long', year: 'numeric' })
  }
  const options = { day: 'numeric', month: 'short', year: 'numeric' } as const
  return `${long(start, options)} to ${long(end, options)}`
}

/** Periods a manager is likely to review around the date of an export. */
export function suggestedPeriods(asOf: string): Period[] {
  const [year, m] = asOf.slice(0, 10).split('-').map(Number)
  const q = Math.floor((m - 1) / 3)
  return [
    quarter(year, q),
    q === 3 ? quarter(year + 1, 0) : quarter(year, q + 1),
    month(year, m - 1),
    m === 12 ? month(year + 1, 0) : month(year, m),
  ]
}
