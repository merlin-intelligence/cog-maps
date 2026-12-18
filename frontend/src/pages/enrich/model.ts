import type { CollectionSummary } from '@/api/collections'
import { plural } from '@/lib/format'

// Same rule as the API: what Qdrant and the per-collection folders accept.
export const COLLECTION_NAME = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$/

export type Destination =
  { mode: 'existing'; collection: string | undefined } | { mode: 'new'; name: string; public: boolean }

/** Whether `name` is taken by one of the caller's collections (adding to it, then). */
export function existingByName(collections: CollectionSummary[], name: string, isPublic: boolean) {
  return collections.find((c) => c.label === name && c.is_public === isPublic)
}

const UNITS = ['bytes', 'KB', 'MB', 'GB']

/** "12 KB", "3.4 MB": binary units, as the upload limit is counted. */
export function formatBytes(bytes: number): string {
  let value = bytes
  let unit = 0
  while (value >= 1024 && unit < UNITS.length - 1) {
    value /= 1024
    unit += 1
  }
  const digits = unit === 0 || value >= 10 ? 0 : 1
  return `${value.toFixed(digits)} ${UNITS[unit]}`
}

export function extensionOf(name: string): string {
  const dot = name.lastIndexOf('.')
  return dot > 0 ? name.slice(dot + 1).toLowerCase() : ''
}

/**
 * The selection with `added` in it. Files are stored under their name, so a file named
 * like one already picked replaces it rather than being sent twice.
 */
export function mergeFiles(current: File[], added: File[]): File[] {
  const byName = new Map(current.map((file) => [file.name, file]))
  for (const file of added) byName.set(file.name, file)
  return [...byName.values()]
}

export function uploadProblem(files: File[], extensions: string[], maxBytes: number): string | null {
  if (files.length === 0) return 'Add at least one file.'
  const accepted = new Set(extensions)
  const unsupported = files.filter((file) => !accepted.has(extensionOf(file.name)))
  if (unsupported.length > 0)
    return `Remove the ${plural(unsupported.length, 'file')} in an unsupported format.`
  if (files.reduce((sum, file) => sum + file.size, 0) > maxBytes)
    return `Over the ${formatBytes(maxBytes)} limit: upload in several goes.`
  return null
}
