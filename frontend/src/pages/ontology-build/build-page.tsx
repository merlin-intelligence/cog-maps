import { CircleAlert, Combine, Hammer, Network, PencilLine, ShieldCheck, type LucideIcon } from 'lucide-react'
import { useId, useState } from 'react'
import { useSearchParams } from 'react-router'

import {
  isActive,
  useBuildCollection,
  useBuildLlmCalls,
  useOntologyBuildState,
  type BuildCollection,
  type BuildOntology,
} from '@/api/building'
import { errorMessage } from '@/api/client'
import { useCollections, type CollectionSummary } from '@/api/collections'
import { CollectionPicker } from '@/components/collection-picker'
import { EmptyState } from '@/components/empty-state'
import { LlmImpacts } from '@/components/llm-impacts-footer'
import { PageHeader } from '@/components/page-header'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectSeparator,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Skeleton } from '@/components/ui/skeleton'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { cn } from 'cn'

import { BuildPanel } from './build-panel'
import { EditPanel } from './edit-panel'
import { ExploreButton } from './explore-button'
import { MergePanel } from './merge-panel'
import { JOB_TITLES, NEW_ONTOLOGY, ontologyName, originTab, tabsFor, TABS, type Tab } from './model'
import { ReasoningPanel } from './reasoning-panel'

const DESCRIPTION =
  'Build an OWL ontology from a collection’s documents, merge two, or edit a copy by chat; then curate it with a reasoner.'

type View = { label: string; hint: string; icon: LucideIcon }

/** A tab's name and hint, for the chosen ontology (null: a new one). */
function view(tab: Tab, ontology: BuildOntology | null): View {
  const origin = ontology?.origin
  switch (tab) {
    case 'build':
      return {
        label: 'Build',
        hint: !ontology
          ? 'From the collection’s documents'
          : origin === 'build'
            ? 'Extract classes and relations from the documents'
            : 'Builds don’t extend it',
        icon: Hammer,
      }
    case 'merge':
      return { label: 'Merge', hint: 'Merge it with another ontology', icon: Combine }
    case 'edit':
      return origin === 'edit'
        ? { label: 'Edit', hint: 'Change it by chatting with an agent', icon: PencilLine }
        : { label: 'Copy & edit', hint: 'Copy it, then change the copy by chat', icon: PencilLine }
    case 'reasoning':
      return { label: 'Reasoning', hint: 'Check, repair and infer', icon: ShieldCheck }
  }
}

const GRID_COLS = ['grid-cols-1', 'grid-cols-2', 'grid-cols-3', 'grid-cols-2 sm:grid-cols-4']

function OntologyPicker({
  id,
  ontologies,
  value,
  onChange,
}: {
  id: string
  ontologies: BuildOntology[]
  value: string
  onChange: (value: string) => void
}) {
  return (
    <Select value={value} onValueChange={onChange}>
      <SelectTrigger id={id} className="w-full sm:w-72">
        <SelectValue />
      </SelectTrigger>
      <SelectContent position="popper">
        <SelectItem value={NEW_ONTOLOGY}>New ontology…</SelectItem>
        {ontologies.length ? <SelectSeparator /> : null}
        {ontologies.map((o) => (
          <SelectItem key={o.id} value={o.id}>
            {ontologyName(o)}
            {o.origin !== 'build' ? (
              <span className="text-xs text-muted-foreground">({JOB_TITLES[o.origin].toLowerCase()})</span>
            ) : null}
            {!o.has_content ? <span className="text-xs text-muted-foreground">(empty)</span> : null}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

type WorkspaceProps = {
  collection: string
  context: BuildCollection
  /** The ontology chosen, or null for a new one. */
  ontology: BuildOntology | null
  /** The tab asked for in the URL, if any. */
  tab: Tab | null
  onTab: (tab: Tab) => void
  onStarted: (ontologyId: string, tab: Tab) => void
}

function Workspace({ collection, context, ontology, tab, onTab, onStarted }: WorkspaceProps) {
  const nameId = useId()
  const [newName, setNewName] = useState('')
  const state = useOntologyBuildState(collection, ontology?.id)
  const running = Object.values(state.data?.jobs ?? {}).some((job) => isActive(job.status))
  const calls = useBuildLlmCalls(collection, ontology?.id ?? '', { poll: running })
  const tabs = tabsFor(ontology)
  const current = tab && tabs.includes(tab) ? tab : originTab(ontology)

  if (ontology && state.error)
    return (
      <Alert variant="destructive">
        <CircleAlert />
        <AlertDescription>{errorMessage(state.error)}</AlertDescription>
      </Alert>
    )
  if (ontology && !state.data)
    return <Skeleton className="h-96 rounded-xl" role="status" aria-label="Loading" />

  return (
    <div className="space-y-6">
      {ontology ? null : (
        <div className="space-y-1.5">
          <Label htmlFor={nameId}>Name of the new ontology</Label>
          <Input
            id={nameId}
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            placeholder="e.g. Contracts"
            maxLength={60}
            className="w-full sm:w-72"
          />
          <p className="text-xs text-muted-foreground">
            The collection’s other ontologies are left as they are.
          </p>
        </div>
      )}
      <Tabs value={current} onValueChange={(value) => onTab(value as Tab)}>
        {/* A full-width bar: one large tab per step. */}
        <TabsList
          aria-label="Steps"
          className={cn(
            'grid w-full gap-1 rounded-xl p-1 group-data-horizontal/tabs:h-auto',
            GRID_COLS[tabs.length - 1],
          )}
        >
          {tabs.map((tab) => {
            const { label, hint, icon: Icon } = view(tab, ontology)
            return (
              <TabsTrigger
                key={tab}
                value={tab}
                className="h-auto flex-col gap-0.5 rounded-lg px-3 py-2.5 whitespace-normal sm:py-3"
              >
                <span className="flex items-center gap-2 text-base">
                  <Icon aria-hidden />
                  {label}
                </span>
                <span aria-hidden className="hidden text-xs font-normal text-muted-foreground sm:block">
                  {hint}
                </span>
              </TabsTrigger>
            )
          })}
        </TabsList>
        <TabsContent value="build" className="pt-4">
          {ontology && ontology.origin !== 'build' ? (
            <p className="text-sm text-muted-foreground">
              This ontology was{' '}
              {ontology.origin === 'merge' ? 'merged from two others' : 'copied from another'}: builds don’t
              extend it. To build one from the documents, choose “New ontology…” above.
            </p>
          ) : (
            <BuildPanel
              key={ontology?.id ?? NEW_ONTOLOGY}
              collection={collection}
              context={context}
              ontology={ontology}
              newName={newName}
              state={state.data}
              onStarted={(id) => onStarted(id, 'build')}
            />
          )}
        </TabsContent>
        {ontology && state.data ? (
          <>
            <TabsContent value="merge" className="pt-4">
              <MergePanel
                key={ontology.id}
                collection={collection}
                ontology={ontology}
                state={state.data}
                onStarted={(id) => onStarted(id, 'merge')}
              />
            </TabsContent>
            <TabsContent value="edit" className="pt-4">
              <EditPanel
                key={ontology.id}
                collection={collection}
                ontology={ontology}
                state={state.data}
                onStarted={(id) => onStarted(id, 'edit')}
              />
            </TabsContent>
          </>
        ) : null}
        {ontology && state.data ? (
          <TabsContent value="reasoning" className="pt-4">
            <ReasoningPanel key={ontology.id} collection={collection} state={state.data} />
          </TabsContent>
        ) : null}
      </Tabs>
      {ontology ? <LlmImpacts calls={calls.data} /> : null}
    </div>
  )
}

function Builder({ collections }: { collections: CollectionSummary[] }) {
  const collectionId = useId()
  const ontologyId = useId()
  const [params, setParams] = useSearchParams()
  const requested = params.get('collection')
  const collection = (
    collections.find((c) => c.id === requested) ??
    collections.find((c) => !c.is_public) ??
    collections[0]!
  ).id
  const context = useBuildCollection(collection)
  const tab = TABS.find((t) => t === params.get('tab')) ?? null

  const update = (changes: Record<string, string | null>, replace = true) =>
    setParams(
      (current) => {
        const next = new URLSearchParams(current)
        for (const [name, value] of Object.entries(changes))
          if (value === null) next.delete(name)
          else next.set(name, value)
        return next
      },
      { replace },
    )

  const ontologies = context.data?.ontologies ?? []
  const chosen = params.get('ontology')
  const ontology =
    chosen === NEW_ONTOLOGY ? null : (ontologies.find((o) => o.id === chosen) ?? ontologies[0] ?? null)

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <div className="space-y-1.5">
          <Label htmlFor={collectionId}>Collection</Label>
          <CollectionPicker
            id={collectionId}
            collections={collections}
            value={collection}
            onChange={(id) => update({ collection: id, ontology: null, tab: null })}
          />
        </div>
        {context.data ? (
          <div className="space-y-1.5">
            <Label htmlFor={ontologyId}>Ontology</Label>
            <OntologyPicker
              id={ontologyId}
              ontologies={ontologies}
              value={ontology?.id ?? NEW_ONTOLOGY}
              onChange={(id) => update({ ontology: id })}
            />
          </div>
        ) : null}
        {ontology?.has_content ? <ExploreButton collection={collection} ontologyId={ontology.id} /> : null}
      </div>
      {context.error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{errorMessage(context.error)}</AlertDescription>
        </Alert>
      ) : !context.data ? (
        <Skeleton className="h-96 rounded-xl" role="status" aria-label="Loading" />
      ) : (
        <Workspace
          key={`${collection}/${ontology?.id ?? NEW_ONTOLOGY}`}
          collection={collection}
          context={context.data}
          ontology={ontology}
          tab={tab}
          onTab={(t) => update({ tab: t })}
          onStarted={(id, started) => update({ ontology: id, tab: started }, false)}
        />
      )}
    </div>
  )
}

export function BuildOntologyPage() {
  const collections = useCollections()
  const writable = collections.data?.filter((c) => c.can_modify)
  return (
    <div className="space-y-8">
      <PageHeader title="Build ontology" description={DESCRIPTION} />
      {collections.error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{errorMessage(collections.error)}</AlertDescription>
        </Alert>
      ) : !writable ? (
        <Skeleton className="h-96 rounded-xl" role="status" aria-label="Loading" />
      ) : writable.length === 0 ? (
        <EmptyState icon={Network} title="No collection to build from">
          Ontologies are built from a collection you can modify: create one in Enrich corpus first.
        </EmptyState>
      ) : (
        <Builder collections={writable} />
      )}
    </div>
  )
}
