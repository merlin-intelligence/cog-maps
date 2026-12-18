import { CircleAlert, FileText, Play, Search, Sprout } from 'lucide-react'
import { useId, useMemo, useState } from 'react'
import { Link } from 'react-router'

import {
  useStartBuild,
  type BuildCollection,
  type BuildOntology,
  type DomainMode,
  type OntologyBuildState,
} from '@/api/building'
import { errorMessage } from '@/api/client'
import { useSearchModel } from '@/api/ontologies'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Spinner } from '@/components/ui/spinner'
import { formatNumber } from '@/lib/format'
import { cn } from 'cn'

import { GuidanceSection } from './guidance-section'
import { BuildResult, JobSection } from './job-section'

function Check({
  checked,
  onChange,
  children,
  className,
}: {
  checked: boolean
  onChange: (checked: boolean) => void
  children: React.ReactNode
  className?: string
}) {
  return (
    <label
      className={cn(
        'flex cursor-pointer items-center gap-2 rounded-md px-2 py-1.5 text-sm hover:bg-accent/60',
        className,
      )}
    >
      <input
        type="checkbox"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
        className="size-4 shrink-0 accent-primary"
      />
      {children}
    </label>
  )
}

/** The documents a build reads: all by default; already processed chunks are skipped anyway. */
function DocumentPicker({
  documents,
  selected,
  onChange,
}: {
  documents: string[]
  selected: Set<string>
  onChange: (selected: Set<string>) => void
}) {
  const filterId = useId()
  const [filter, setFilter] = useState('')
  const shown = documents.filter((d) => d.toLowerCase().includes(filter.trim().toLowerCase()))
  const toggle = (doc: string, on: boolean) => {
    const next = new Set(selected)
    if (on) next.add(doc)
    else next.delete(doc)
    onChange(next)
  }
  return (
    <fieldset className="space-y-2">
      <legend className="font-medium">Documents</legend>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm text-muted-foreground">
          {formatNumber(selected.size)} of {formatNumber(documents.length)} selected. Chunks a previous build
          processed are skipped.
        </p>
        <div className="flex gap-1">
          <Button type="button" variant="ghost" size="sm" onClick={() => onChange(new Set(documents))}>
            All
          </Button>
          <Button type="button" variant="ghost" size="sm" onClick={() => onChange(new Set())}>
            None
          </Button>
        </div>
      </div>
      {documents.length > 8 ? (
        <div className="relative max-w-sm">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
          <label htmlFor={filterId} className="sr-only">
            Filter the documents
          </label>
          <Input
            id={filterId}
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter the documents"
            className="pl-8"
          />
        </div>
      ) : null}
      <div className="grid max-h-64 gap-0.5 overflow-y-auto rounded-lg border bg-background p-1 sm:grid-cols-2">
        {shown.map((doc) => (
          <Check key={doc} checked={selected.has(doc)} onChange={(on) => toggle(doc, on)}>
            <FileText className="size-4 shrink-0 text-muted-foreground" aria-hidden />
            <span className="truncate" title={doc}>
              {doc}
            </span>
          </Check>
        ))}
        {shown.length === 0 ? (
          <p className="p-2 text-sm text-muted-foreground">No document matches.</p>
        ) : null}
      </div>
    </fieldset>
  )
}

type BuildPanelProps = {
  collection: string
  context: BuildCollection
  /** The ontology built (extended), or null for a new one named `newName`. */
  ontology: BuildOntology | null
  newName: string
  state: OntologyBuildState | undefined
  onStarted: (ontologyId: string) => void
}

/** Build an ontology from the collection's documents, guided by the domain, reusing seeds. */
export function BuildPanel({ collection, context, ontology, newName, state, onStarted }: BuildPanelProps) {
  const model = useSearchModel()
  const start = useStartBuild(collection)
  // The ontology's last build's choices, until changed here.
  // No domain guidance unless asked for.
  const [domainMode, setDomainMode] = useState<DomainMode>('none')
  const [seeds, setSeeds] = useState<Set<string> | null>(null)
  const [documents, setDocuments] = useState<Set<string>>(() => new Set(context.documents))
  const chosenSeeds = useMemo(
    () => seeds ?? new Set((state?.seed_ids ?? []).filter((s) => context.seeds.includes(s))),
    [seeds, state, context.seeds],
  )

  const job = state?.jobs.build
  const busy = Boolean(ontology?.busy)
  const named = ontology !== null || newName.trim() !== ''
  const problem = model.data?.problem
  const canLaunch = named && documents.size > 0 && !busy && !problem && !start.isPending

  if (context.documents.length === 0)
    return (
      <p className="text-sm text-muted-foreground">
        This collection has no document yet: add some from <Link to="/corpus/enrich">Enrich corpus</Link>.
      </p>
    )

  return (
    <div className="space-y-6">
      <GuidanceSection
        collection={collection}
        context={context}
        mode={domainMode}
        onModeChange={setDomainMode}
      />
      <DocumentPicker documents={context.documents} selected={documents} onChange={setDocuments} />

      <fieldset className="space-y-2">
        <legend className="font-medium">Seed ontologies to reuse</legend>
        {context.seeds.length ? (
          <>
            <p className="text-sm text-muted-foreground">
              Reference ontologies the agent searches and reuses terms from, under their own URIs.
            </p>
            <div className="flex flex-wrap gap-1">
              {context.seeds.map((seed) => (
                <Check
                  key={seed}
                  checked={chosenSeeds.has(seed)}
                  className="border"
                  onChange={(on) => {
                    const next = new Set(chosenSeeds)
                    if (on) next.add(seed)
                    else next.delete(seed)
                    setSeeds(next)
                  }}
                >
                  <Sprout className="size-4 text-muted-foreground" aria-hidden />
                  <span className="font-mono text-xs">{seed}</span>
                </Check>
              ))}
            </div>
          </>
        ) : (
          <p className="text-sm text-muted-foreground">
            No seed ontology loaded: administrators load them from the Manage page.
          </p>
        )}
      </fieldset>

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
          {ontology
            ? 'Building again extends this ontology with the chunks not processed yet.'
            : named
              ? 'Creates the ontology, then builds it.'
              : 'Name the new ontology above to build it.'}
          {model.data && !problem ? (
            <>
              {' '}
              Agent: <span className="font-mono text-xs">{model.data.model}</span>.
            </>
          ) : null}
        </p>
        <Button
          disabled={!canLaunch}
          onClick={() =>
            start.mutate(
              {
                ...(ontology ? { ontology_id: ontology.id } : { name: newName.trim() }),
                documents: [...documents],
                domain_mode: domainMode,
                seed_ids: [...chosenSeeds],
              },
              { onSuccess: (started) => onStarted(started.ontology_id) },
            )
          }
        >
          {start.isPending ? <Spinner /> : <Play />}
          Launch the build
        </Button>
      </div>
      {busy && !job ? (
        <p className="text-sm text-muted-foreground">A job is running on this ontology.</p>
      ) : null}

      {job ? (
        <JobSection
          key={job.id}
          jobId={job.id}
          collection={collection}
          result={(j) => <BuildResult job={j} />}
        />
      ) : null}
    </div>
  )
}
