import { CircleAlert, CircleCheck, Download, History, Play, RotateCcw } from 'lucide-react'
import { useId, useState } from 'react'

import {
  backupUrl,
  useRestoreBackup,
  useStartReasoning,
  type BuildJob,
  type OntologyBuildState,
  type ReasoningRequest,
} from '@/api/building'
import { errorMessage } from '@/api/client'
import { useSearchModel } from '@/api/ontologies'
import { ConfirmDialog } from '@/components/confirm-dialog'
import { StatTile } from '@/components/stat-tile'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Spinner } from '@/components/ui/spinner'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'

import { JobSection } from './job-section'
import { backupDate, PROBLEMS, reasoningResult } from './model'

type Option = Exclude<keyof ReasoningRequest, 'max_rounds'>

const OPTIONS: { key: Option; label: string; hint: string }[] = [
  {
    key: 'dedup',
    label: 'Merge duplicates',
    hint: 'First, pairs of classes with near-identical labels or definitions are reviewed: merged or kept.',
  },
  {
    key: 'fix_orphans',
    label: 'Also connect orphans',
    hint: 'Classes and individuals linked to nothing: connected only when the source text says what they are.',
  },
  {
    key: 'enrich_disjointness',
    label: 'Declare disjoint classes',
    hint: 'Sibling classes that can never share an instance, which lets the reasoner find contradictions.',
  },
  {
    key: 'infer',
    label: 'Materialise inferences',
    hint: 'What the ontology entails but does not assert is written in, marked as inferred (needs Java).',
  },
  {
    key: 'review_inferences',
    label: 'Review inferences first',
    hint: 'The agent reads each new inference with why it holds, and fixes the axiom behind an absurd one.',
  },
]

/** What a reasoning run did: changes, duplicates, disjointness, inferences, and every check's problems. */
function ReasoningResultView({ job }: { job: BuildJob }) {
  const result = reasoningResult(job.result)
  const checks = result.checks ?? []
  const materialized = result.inferences?.materialized
  return (
    <div className="space-y-3">
      <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <StatTile label="Changes applied" value={result.changes ?? 0} />
        <StatTile label="Duplicate candidates" value={result.dedup_pairs ?? 0} />
        <StatTile label="Disjoint pairs declared" value={result.disjoint_added ?? 0} />
        <StatTile label="Inferences written" value={materialized ?? '—'} />
      </dl>
      {checks.length ? (
        <div className="overflow-x-auto rounded-lg border">
          <Table aria-label="Checks">
            <TableHeader>
              <TableRow>
                <TableHead>Check</TableHead>
                <TableHead>Consistent</TableHead>
                {Object.values(PROBLEMS).map((label) => (
                  <TableHead key={label} className="text-right whitespace-normal">
                    {label}
                  </TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {checks.map((check, i) => (
                <TableRow key={i}>
                  <TableCell className="font-medium whitespace-normal">{check.label}</TableCell>
                  <TableCell>{check.consistent === null ? '?' : check.consistent ? 'Yes' : 'No'}</TableCell>
                  {(Object.keys(PROBLEMS) as (keyof typeof PROBLEMS)[]).map((key) => (
                    <TableCell key={key} className="text-right tabular-nums">
                      {check[key] ?? 0}
                    </TableCell>
                  ))}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      ) : null}
      {checks.some((c) => c.reasoner_error) ? (
        <p className="text-sm text-muted-foreground">
          The OWL reasoner (Pellet) could not run: only the SPARQL integrity checks did. It needs Java 11 or
          later on the server; the log has the error.
        </p>
      ) : null}
    </div>
  )
}

function Backups({ collection, state }: { collection: string; state: OntologyBuildState }) {
  const restore = useRestoreBackup(collection, state.ontology.id)
  const [restored, setRestored] = useState<string | null>(null)
  if (!state.backups.length) return null
  return (
    <section aria-label="Backups" className="space-y-2">
      <h3 className="flex items-center gap-2 font-medium">
        <History className="size-4 text-muted-foreground" aria-hidden />
        Backups ({state.backups.length})
      </h3>
      <p className="text-sm text-muted-foreground">
        Taken before each reasoning run and chat edit. Restoring replaces the ontology&apos;s graph with the
        backup.
      </p>
      {restored ? (
        <Alert>
          <CircleCheck className="text-primary" />
          <AlertDescription>Ontology restored to the backup of {backupDate(restored)}.</AlertDescription>
        </Alert>
      ) : null}
      <ul className="divide-y rounded-lg border bg-background">
        {state.backups.map((id) => (
          <li key={id} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-sm">
            <span className="font-mono text-xs tabular-nums">{backupDate(id)}</span>
            <span className="flex gap-1">
              <Button asChild variant="ghost" size="sm">
                <a href={backupUrl(collection, state.ontology.id, id)} download>
                  <Download />
                  Turtle
                </a>
              </Button>
              <ConfirmDialog
                trigger={
                  <Button variant="ghost" size="sm" disabled={state.ontology.busy}>
                    <RotateCcw />
                    Restore
                  </Button>
                }
                title={`Restore the backup of ${backupDate(id)}?`}
                description={
                  <p>
                    The ontology&apos;s graph is replaced with this backup. Its semantic index stays as it is
                    now.
                  </p>
                }
                confirmLabel="Restore"
                onConfirm={async () => {
                  await restore.mutateAsync(id)
                  setRestored(id)
                }}
              />
            </span>
          </li>
        ))}
      </ul>
    </section>
  )
}

/** Curate the ontology with the OWL reasoner and an agent working from the source chunks. */
export function ReasoningPanel({ collection, state }: { collection: string; state: OntologyBuildState }) {
  const ids = { rounds: useId() }
  const model = useSearchModel()
  const start = useStartReasoning(collection, state.ontology.id)
  const [options, setOptions] = useState<ReasoningRequest>({
    max_rounds: 3,
    dedup: true,
    fix_orphans: true,
    enrich_disjointness: true,
    infer: true,
    review_inferences: true,
  })
  const job = state.jobs.reasoning
  const problem = model.data?.problem
  const busy = state.ontology.busy

  return (
    <div className="space-y-6">
      <p className="text-sm text-muted-foreground">
        Curates the ontology with the Pellet OWL reasoner and an agent working from the source chunks: merges
        duplicate classes, repairs logical problems (inconsistency, unsatisfiable classes, subclass cycles,
        domain and range violations, untyped individuals, unknown terms, orphans), declares disjoint sibling
        classes, then writes in what the ontology entails, marked as inferred. The ontology is backed up
        before the first change.
      </p>
      <fieldset className="grid gap-x-6 gap-y-2 sm:grid-cols-2">
        <legend className="sr-only">Options</legend>
        {OPTIONS.map(({ key, label, hint }) => {
          const disabled = key === 'review_inferences' && !options.infer
          return (
            <label key={key} className="flex gap-2.5 rounded-md p-2 hover:bg-accent/60">
              <input
                type="checkbox"
                checked={Boolean(options[key]) && !disabled}
                disabled={disabled}
                onChange={(e) => setOptions({ ...options, [key]: e.target.checked })}
                className="mt-0.5 size-4 shrink-0 accent-primary"
              />
              <span className="space-y-0.5">
                <span className="block text-sm font-medium">{label}</span>
                <span className="block text-xs text-muted-foreground">{hint}</span>
              </span>
            </label>
          )
        })}
        <div className="space-y-1 p-2">
          <Label htmlFor={ids.rounds}>Rounds at most</Label>
          <Input
            id={ids.rounds}
            type="number"
            min={1}
            max={10}
            value={options.max_rounds}
            onChange={(e) =>
              setOptions({ ...options, max_rounds: Math.min(10, Math.max(1, Number(e.target.value) || 1)) })
            }
            className="w-24"
          />
          <p className="text-xs text-muted-foreground">
            Check, fix, check again: stops early once nothing is left.
          </p>
        </div>
      </fieldset>
      <p className="text-sm text-muted-foreground">
        Seeds (those of the last build): {state.seed_ids.length ? state.seed_ids.join(', ') : 'none'}.
      </p>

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
          {busy ? 'A job is running on this ontology.' : null}
          {model.data && !problem ? (
            <>
              {' '}
              Agent: <span className="font-mono text-xs">{model.data.model}</span>.
            </>
          ) : null}
        </p>
        <Button
          disabled={busy || Boolean(problem) || start.isPending}
          onClick={() =>
            start.mutate({ ...options, review_inferences: options.infer && options.review_inferences })
          }
        >
          {start.isPending ? <Spinner /> : <Play />}
          Launch the reasoning
        </Button>
      </div>

      {job ? (
        <JobSection
          key={job.id}
          jobId={job.id}
          collection={collection}
          result={(j) => <ReasoningResultView job={j} />}
        />
      ) : null}
      <Backups collection={collection} state={state} />
    </div>
  )
}
