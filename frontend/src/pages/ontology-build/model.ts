import type { BuildJobKind, BuildOntology, DomainMode, EditChange } from '@/api/building'
import { ontologyLabel, type OntologySummary } from '@/api/ontologies'

export const JOB_TITLES: Record<BuildJobKind, string> = {
  build: 'Build',
  merge: 'Merge',
  edit: 'Copy',
  reasoning: 'Reasoning',
}

/** Where the domain guidance comes from, once the build is to use one. */
export const GUIDANCE_KINDS: Record<Exclude<DomainMode, 'none'>, { label: string; hint: string }> = {
  llm: {
    label: 'Discovered by an LLM',
    hint: 'A model reads a sample of the documents and describes the domain.',
  },
  manual: { label: 'Written by hand', hint: 'Your own description of what to look for.' },
}

/** The problem counts of a reasoning check, in the order shown. */
export const PROBLEMS = {
  unsatisfiable: 'Unsatisfiable classes',
  cycles: 'Subclass cycles',
  domain: 'Domain violations',
  range: 'Range violations',
  untyped: 'Untyped individuals',
  kind: 'Property kind mismatches',
  unknown_terms: 'Unknown terms',
  orphans: 'Orphans',
} as const

export type ReasoningCheck = {
  label: string
  consistent: boolean | null
  reasoner_error?: string | null
} & Partial<Record<keyof typeof PROBLEMS, number>>

export type ReasoningResult = {
  changes?: number
  dedup_pairs?: number
  disjoint_added?: number
  inferences?: { materialized?: number } | null
  checks?: ReasoningCheck[]
}

/** A reasoning run's result: runs from before dedup, disjointness and inferences only kept the checks. */
export function reasoningResult(result: unknown): ReasoningResult {
  if (Array.isArray(result)) return { checks: result as ReasoningCheck[] }
  return (result ?? {}) as ReasoningResult
}

/** The value of the "new ontology" choice in the ontology picker. */
export const NEW_ONTOLOGY = '+new'

/** "Default", or the ontology's name. */
export function ontologyName(ontology: Pick<BuildOntology, 'name'>) {
  return ontology.name || 'Default'
}

/** A backup's date, from its id (YYYYMMDD-HHMMSS). */
export function backupDate(id: string) {
  return `${id.slice(0, 4)}-${id.slice(4, 6)}-${id.slice(6, 8)} ${id.slice(9, 11)}:${id.slice(11, 13)}:${id.slice(13, 15)}`
}

export const TABS = ['build', 'merge', 'edit', 'reasoning'] as const
export type Tab = (typeof TABS)[number]

/** The tabs an ontology has: building it, the reasoning once it has content, merging it with
 * another, copying it to edit by chat (editing it by chat, for a copy). */
export function tabsFor(ontology: BuildOntology | null): Tab[] {
  // A new ontology is built from documents: merges and copies start from an existing one.
  if (!ontology) return ['build']
  return ontology.has_content ? ['build', 'reasoning', 'merge', 'edit'] : ['build', 'merge', 'edit']
}

/** The tab shown first: how the ontology was made. */
export function originTab(ontology: BuildOntology | null): Tab {
  return ontology?.origin ?? 'build'
}

/** The ontology in Explore ontology, on its Browse tab: where to look at it. */
export function exploreUrl(collection: string, ontologyId: string) {
  return `/ontology/explore?${new URLSearchParams({ ontology: `${collection}/${ontologyId}`, tab: 'browse' })}`
}

/** What a merge did (its job's result). */
export type MergeResult = {
  equivalent?: number
  subsumptions?: number
  not_applied?: number
  check?: { issues?: number } | null
  correspondences?: {
    kind: string
    other: string
    relation: string
    reference: string
    confidence: number
    applied: boolean
    reason: string
  }[]
}

/** "collection — name" of an ontology merged or copied from (its id if no longer listed). */
export function sourceLabel(
  ontologies: OntologySummary[] | undefined,
  collection: string,
  ontologyId: string,
) {
  const found = ontologies?.find((o) => o.collection === collection && o.id === ontologyId)
  return found ? ontologyLabel(found) : ontologyId
}

/** How a change the editing agent proposed is shown, by what became of it. */
export const CHANGE_STATUS: Record<
  EditChange['status'],
  { label: string; variant: 'default' | 'secondary' | 'destructive' | 'outline' }
> = {
  proposed: { label: 'Proposed', variant: 'outline' },
  applied: { label: 'Applied', variant: 'default' },
  failed: { label: 'Failed', variant: 'destructive' },
  discarded: { label: 'Discarded', variant: 'secondary' },
  undone: { label: 'Undone', variant: 'secondary' },
}
