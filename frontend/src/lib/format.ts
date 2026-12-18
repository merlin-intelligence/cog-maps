const numberFormat = new Intl.NumberFormat('en')

export function formatNumber(value: number): string {
  return numberFormat.format(value)
}

/** `count` and the noun, singular or plural: "1 chunk", "3 chunks". */
export function plural(count: number, singular: string, pluralForm = `${singular}s`): string {
  return `${formatNumber(count)} ${count === 1 ? singular : pluralForm}`
}

/** Whether `value` is a real YYYY-MM-DD date. */
export function isIsoDate(value: string | null): value is string {
  if (!value || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return false
  const date = new Date(`${value}T00:00:00Z`)
  return !Number.isNaN(date.getTime()) && date.toISOString().startsWith(value)
}

const longDateFormat = new Intl.DateTimeFormat('en-GB', {
  weekday: 'long',
  day: 'numeric',
  month: 'long',
  year: 'numeric',
  timeZone: 'UTC',
})

/** "Monday 1 December 2026" from YYYY-MM-DD, without shifting the day across time zones. */
export function formatLongDate(iso: string): string {
  // Assembled from parts: the separators Intl puts between them vary across ICU versions.
  const parts = Object.fromEntries(
    longDateFormat.formatToParts(new Date(`${iso}T00:00:00Z`)).map((part) => [part.type, part.value]),
  )
  return `${parts.weekday} ${parts.day} ${parts.month} ${parts.year}`
}

const shortDateFormat = new Intl.DateTimeFormat('en-GB', {
  day: 'numeric',
  month: 'short',
  year: 'numeric',
  timeZone: 'UTC',
})

/** "8 Oct 2026" from YYYY-MM-DD. */
export function formatShortDate(iso: string): string {
  const parts = Object.fromEntries(
    shortDateFormat.formatToParts(new Date(`${iso}T00:00:00Z`)).map((part) => [part.type, part.value]),
  )
  return `${parts.day} ${parts.month} ${parts.year}`
}
