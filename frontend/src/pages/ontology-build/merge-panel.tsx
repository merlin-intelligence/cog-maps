import { CircleAlert, Download, Info, Play } from 'lucide-react'
import { useId, useState } from 'react'

import {
  alignmentUrl,
  useStartMerge,
  type BuildJob,
  type BuildOntology,
  type OntologyBuildState,
} from '@/api/building'
import { errorMessage } from '@/api/client'
import { ontologyKey, useOntologies, useSearchModel, type OntologySummary } from '@/api/ontologies'
import { StatTile } from '@/components/stat-tile'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Skeleton } from '@/components/ui/skeleton'
import { Slider } from '@/components/ui/slider'
import { Spinner } from '@/components/ui/spinner'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { OntologyPicker } from '@/pages/ontology/ontology-picker'

import { JobSection } from './job-section'
import { ontologyName, sourceLabel, type MergeResult } from './model'
import { NameField } from './name-field'

function toSource(key: string) {
  const [collection, id] = key.split('/') as [string, string]
  return { collection, id }
}

const ROLES = {
  reference: {
    label: 'The reference',
    hint: 'Kept as it is: an entity of the other meaning the same thing is merged into its own, under its URI, label and definition.',
  },
  merged: {
    label: 'Merged into the other',
    hint: 'The other is kept as it is: an entity of this one meaning the same thing is merged into the other’s.',
  },
} as const
type Role = keyof typeof ROLES

type MergeFormProps = {
  collection: string
  /** The ontology chosen at the top: one of the two merged. */
  ontology: BuildOntology
  onStarted: (ontologyId: string) => void
}

/** Merge the chosen ontology with another, of any collection the user can see, into a new one. */
export function MergeForm({ collection, ontology, onStarted }: MergeFormProps) {
  const ids = { role: useId(), other: useId(), confidence: useId() }
  const ontologies = useOntologies()
  const model = useSearchModel()
  const start = useStartMerge(collection)
  const [name, setName] = useState('')
  const [role, setRole] = useState<Role>('reference')
  const [other, setOther] = useState<string>()
  const [minConfidence, setMinConfidence] = useState(0.7)

  if (!ontology.has_content)
    return (
      <p className="text-sm text-muted-foreground">
        This ontology has no content yet: build it before merging it with another.
      </p>
    )
  if (ontologies.error)
    return (
      <Alert variant="destructive">
        <CircleAlert />
        <AlertDescription>{errorMessage(ontologies.error)}</AlertDescription>
      </Alert>
    )
  if (!ontologies.data) return <Skeleton className="h-48 rounded-xl" role="status" aria-label="Loading" />
  const self = `${collection}/${ontology.id}`
  const others = ontologies.data.filter((o: OntologySummary) => ontologyKey(o) !== self)
  if (others.length === 0)
    return (
      <p className="text-sm text-muted-foreground">
        Merging needs another ontology with content, of any collection you can see: build one first.
      </p>
    )

  const chosenOther = others.some((o) => ontologyKey(o) === other) ? other! : ontologyKey(others[0]!)
  const [reference, merged] = role === 'reference' ? [self, chosenOther] : [chosenOther, self]
  const problem = model.data?.problem
  const named = name.trim() !== ''

  return (
    <div className="space-y-6">
      <p className="text-sm text-muted-foreground">
        Merges <span className="font-medium text-foreground">{ontologyName(ontology)}</span> with another
        ontology into a new one; both are left unchanged. Their entities are aligned: the agent judges each
        pair of similar ones, from their definitions and source text, as the same thing (merged), more
        specific (linked under it) or unrelated.
      </p>
      <div className="grid gap-4 sm:grid-cols-2">
        <div className="space-y-1.5">
          <Label htmlFor={ids.other}>Ontology to merge it with</Label>
          <OntologyPicker id={ids.other} ontologies={others} value={chosenOther} onChange={setOther} />
        </div>
        <div className="space-y-1.5">
          <Label htmlFor={ids.role}>{ontologyName(ontology)} is</Label>
          <Select value={role} onValueChange={(value) => setRole(value as Role)}>
            <SelectTrigger id={ids.role} className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent position="popper">
              {(Object.keys(ROLES) as Role[]).map((r) => (
                <SelectItem key={r} value={r}>
                  {ROLES[r].label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <p className="text-xs text-muted-foreground">
            {ROLES[role].hint} Pick the better curated one as the reference.
          </p>
        </div>
      </div>
      <div className="max-w-sm space-y-2">
        <div className="flex items-center justify-between">
          <Label htmlFor={ids.confidence}>Minimum confidence</Label>
          <span className="font-mono text-sm tabular-nums">{minConfidence.toFixed(2)}</span>
        </div>
        <Slider
          id={ids.confidence}
          min={0.5}
          max={0.95}
          step={0.05}
          value={[minConfidence]}
          onValueChange={([value]) => setMinConfidence(value ?? 0.7)}
          aria-label="Minimum confidence"
        />
        <p className="text-xs text-muted-foreground">
          Correspondences the agent is less sure of are only listed in the alignment, not applied.
        </p>
      </div>
      <NameField
        value={name}
        onChange={setName}
        hint="The merge creates it; it is never extended by builds."
      />

      {problem ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{problem}</AlertDescription>
        </Alert>
      ) : null}
      {start.error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{errorMessage(start.error)}</AlertDescription>
        </Alert>
      ) : null}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t pt-4">
        <p className="text-sm text-muted-foreground">
          {named ? 'Creates the ontology, then merges the two into it.' : 'Name the new ontology to merge.'}
          {model.data && !problem ? (
            <>
              {' '}
              Agent: <span className="font-mono text-xs">{model.data.model}</span>.
            </>
          ) : null}
        </p>
        <Button
          disabled={!named || Boolean(problem) || start.isPending}
          onClick={() =>
            start.mutate(
              {
                name: name.trim(),
                reference: toSource(reference),
                other: toSource(merged),
                min_confidence: minConfidence,
              },
              { onSuccess: (job) => onStarted(job.ontology_id) },
            )
          }
        >
          {start.isPending ? <Spinner /> : <Play />}
          Launch the merge
        </Button>
      </div>
    </div>
  )
}

/** What a merge did: correspondences applied or not, the alignment, and the final check. */
function MergeResultView({ collection, job }: { collection: string; job: BuildJob }) {
  const result = (job.result ?? {}) as MergeResult
  const rows = result.correspondences ?? []
  const issues = result.check?.issues
  return (
    <div className="space-y-3">
      <dl className="grid gap-3 sm:grid-cols-3">
        <StatTile
          label="Entities merged"
          value={result.equivalent ?? 0}
          sub="Judged the same as one of the reference"
        />
        <StatTile
          label="Subclass links added"
          value={result.subsumptions ?? 0}
          sub="Judged more specific than one"
        />
        <StatTile
          label="Not applied"
          value={result.not_applied ?? 0}
          sub="Too unsure, or not fitting: to review"
        />
      </dl>
      {issues ? (
        <Alert>
          <Info />
          <AlertDescription>
            The check of the merged ontology found {issues} {issues === 1 ? 'issue' : 'issues'}: run the
            reasoning to fix them and merge the remaining duplicates.
          </AlertDescription>
        </Alert>
      ) : null}
      {rows.length ? (
        <details className="group rounded-lg border">
          <summary className="cursor-pointer px-3 py-2 text-sm font-medium">
            Alignment ({rows.length} {rows.length === 1 ? 'correspondence' : 'correspondences'})
          </summary>
          <div className="space-y-2 border-t p-3">
            <Button asChild variant="outline" size="sm">
              <a href={alignmentUrl(collection, job.ontology_id)} download>
                <Download />
                Alignment (SSSOM)
              </a>
            </Button>
            <div className="max-h-[28rem] overflow-auto rounded-md border">
              <Table aria-label="Alignment">
                <TableHeader>
                  <TableRow>
                    <TableHead>Merged entity</TableHead>
                    <TableHead>Relation</TableHead>
                    <TableHead>Reference entity</TableHead>
                    <TableHead className="text-right">Confidence</TableHead>
                    <TableHead>Applied</TableHead>
                    <TableHead>Reason</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {rows.map((row, i) => (
                    <TableRow key={i}>
                      <TableCell className="align-top">
                        {row.other}
                        <span className="block text-xs text-muted-foreground">{row.kind}</span>
                      </TableCell>
                      <TableCell className="align-top">{row.relation}</TableCell>
                      <TableCell className="align-top">{row.reference}</TableCell>
                      <TableCell className="text-right align-top tabular-nums">
                        {row.confidence.toFixed(2)}
                      </TableCell>
                      <TableCell className="align-top">{row.applied ? 'Yes' : 'No'}</TableCell>
                      <TableCell className="min-w-64 align-top text-xs whitespace-normal text-muted-foreground">
                        {row.reason}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          </div>
        </details>
      ) : null}
    </div>
  )
}

/** A merged ontology: where it comes from, and its merge run. */
export function MergeInfo({
  collection,
  ontology,
  state,
}: {
  collection: string
  ontology: BuildOntology
  state: OntologyBuildState
}) {
  const job = state.jobs.merge
  const options = (job?.options ?? {}) as Record<string, string>
  const ontologies = useOntologies()
  const label = (oid: string, coll: string) => sourceLabel(ontologies.data, coll, oid)
  return (
    <div className="space-y-4">
      {job ? (
        <p className="text-sm text-muted-foreground">
          <span className="font-medium text-foreground">
            {label(options.other ?? '', options.other_collection ?? '')}
          </span>{' '}
          merged into{' '}
          <span className="font-medium text-foreground">
            {label(options.reference ?? '', options.reference_collection ?? '')}
          </span>{' '}
          (reference). Builds don’t extend {ontology.name || 'it'}: refine it with the reasoning.
        </p>
      ) : null}
      {job ? (
        <JobSection
          key={job.id}
          jobId={job.id}
          collection={collection}
          result={(j) => <MergeResultView collection={collection} job={j} />}
          failureHint="Delete this ontology from the Manage page to merge again."
        />
      ) : null}
    </div>
  )
}

/** The Merge tab: how the chosen ontology was merged, if it was; then merging it with another. */
export function MergePanel({
  collection,
  ontology,
  state,
  onStarted,
}: {
  collection: string
  ontology: BuildOntology
  state: OntologyBuildState
  onStarted: (ontologyId: string) => void
}) {
  const merged = state.jobs.merge
  if (!merged) return <MergeForm collection={collection} ontology={ontology} onStarted={onStarted} />
  return (
    <div className="space-y-8">
      <section aria-label="How it was merged" className="space-y-3">
        <h3 className="font-medium">How it was merged</h3>
        <MergeInfo collection={collection} ontology={ontology} state={state} />
      </section>
      {merged.status === 'done' ? (
        <section aria-label="Merge it with another" className="space-y-3 border-t pt-6">
          <h3 className="font-medium">Merge it with another ontology</h3>
          <MergeForm collection={collection} ontology={ontology} onStarted={onStarted} />
        </section>
      ) : null}
    </div>
  )
}
