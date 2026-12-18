import { Braces, CircleAlert, MessagesSquare, Network, Waypoints, type LucideIcon } from 'lucide-react'
import { useId } from 'react'
import { useSearchParams } from 'react-router'

import { errorMessage } from '@/api/client'
import { ontologyKey, useOntologies, type OntologySummary } from '@/api/ontologies'
import { EmptyState } from '@/components/empty-state'
import { PageHeader } from '@/components/page-header'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Label } from '@/components/ui/label'
import { Skeleton } from '@/components/ui/skeleton'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'

import { AskPanel } from './ask-panel'
import { BrowsePanel } from './browse-panel'
import { OntologyPicker } from './ontology-picker'
import { SparqlPanel } from './sparql-panel'

const DESCRIPTION =
  'Ask questions over an ontology, browse its classes and individuals, or query it in SPARQL.'
const TABS = ['ask', 'browse', 'sparql'] as const
type Tab = (typeof TABS)[number]

const VIEWS: Record<Tab, { label: string; hint: string; icon: LucideIcon }> = {
  ask: { label: 'Ask', hint: 'Questions to an agent that reads the ontology', icon: MessagesSquare },
  browse: { label: 'Browse', hint: 'Classes, individuals and their links', icon: Waypoints },
  sparql: { label: 'SPARQL', hint: 'Read-only queries', icon: Braces },
}

function Explorer({ ontologies }: { ontologies: OntologySummary[] }) {
  const pickerId = useId()
  const [params, setParams] = useSearchParams()
  const requested = params.get('ontology')
  const ontology = ontologies.find((o) => ontologyKey(o) === requested) ?? ontologies[0]!
  const tab: Tab = TABS.includes(params.get('tab') as Tab) ? (params.get('tab') as Tab) : 'ask'
  const key = ontologyKey(ontology)

  const update = (changes: Record<string, string>) =>
    setParams(
      (current) => {
        const next = new URLSearchParams(current)
        for (const [name, value] of Object.entries(changes)) next.set(name, value)
        return next
      },
      { replace: true },
    )

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-3">
        <Label htmlFor={pickerId} className="text-muted-foreground">
          Ontology
        </Label>
        <OntologyPicker
          id={pickerId}
          ontologies={ontologies}
          value={key}
          onChange={(k) => update({ ontology: k })}
        />
      </div>
      <Tabs value={tab} onValueChange={(value) => update({ tab: value })}>
        {/* A full-width bar: one large tab per view. */}
        <TabsList
          aria-label="Views"
          className="grid w-full grid-cols-3 gap-1 rounded-xl p-1 group-data-horizontal/tabs:h-auto"
        >
          {TABS.map((view) => {
            const { label, hint, icon: Icon } = VIEWS[view]
            return (
              <TabsTrigger
                key={view}
                value={view}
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
        <TabsContent value="ask" className="pt-4">
          <AskPanel key={key} ontology={ontology} />
        </TabsContent>
        <TabsContent value="browse" className="pt-4">
          <BrowsePanel ontology={ontology} />
        </TabsContent>
        <TabsContent value="sparql" className="pt-4">
          <SparqlPanel key={key} ontology={ontology} />
        </TabsContent>
      </Tabs>
    </div>
  )
}

export function ExploreOntologyPage() {
  const ontologies = useOntologies()
  return (
    <div className="space-y-8">
      <PageHeader title="Explore ontology" description={DESCRIPTION} />
      {ontologies.error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{errorMessage(ontologies.error)}</AlertDescription>
        </Alert>
      ) : !ontologies.data ? (
        <Skeleton className="h-96 rounded-xl" role="status" aria-label="Loading" />
      ) : ontologies.data.length === 0 ? (
        <EmptyState icon={Network} title="No ontology yet">
          Build one from a collection first: its ontologies then show up here.
        </EmptyState>
      ) : (
        <Explorer ontologies={ontologies.data} />
      )}
    </div>
  )
}
