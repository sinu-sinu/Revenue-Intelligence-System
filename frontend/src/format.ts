export function money(value: number | null, currency: string): string {
  if (value === null) return 'No amount'
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency,
    minimumFractionDigits: 0,
    maximumFractionDigits: 2,
  }).format(value)
}

/** Shows + or − so direction never depends on color. */
export function signedMoney(value: number, currency: string): string {
  if (value === 0) return money(0, currency)
  return `${value > 0 ? '+' : '−'}${money(Math.abs(value), currency)}`
}

/** Takes an ISO date or time and formats the calendar day as written, with no time zone shift. */
export function day(iso: string | null): string {
  if (!iso) return 'No date'
  return new Date(`${iso.slice(0, 10)}T00:00:00Z`).toLocaleDateString('en-GB', {
    day: 'numeric',
    month: 'short',
    year: 'numeric',
    timeZone: 'UTC',
  })
}

/** Readable text for a failed request, including the API's own explanation. */
export function errorText(error: unknown): string {
  const detail = (error as any)?.response?.data?.detail
  if (typeof detail === 'string') return detail
  if (typeof detail?.message === 'string') return detail.message
  if (Array.isArray(detail) && detail[0]?.msg) return detail[0].msg
  if ((error as any)?.response) return `The server returned an error (${(error as any).response.status}).`
  return 'The API did not respond. Check that it is running.'
}

export function shortDay(iso: string): string {
  return new Date(`${iso.slice(0, 10)}T00:00:00Z`).toLocaleDateString('en-GB', {
    day: 'numeric',
    month: 'short',
    timeZone: 'UTC',
  })
}

/** 0.4312 becomes "43%". Never shows 0% or 100%, because a prediction is never certain. */
export function percent(share: number): string {
  if (share > 0 && share < 0.01) return 'under 1%'
  if (share < 1 && share > 0.99) return 'over 99%'
  return `${Math.round(share * 100)}%`
}

export function count(value: number): string {
  return value.toLocaleString('en-US')
}
