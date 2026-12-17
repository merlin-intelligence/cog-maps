import { FolderOpen, Network, ServerOff } from 'lucide-react'
import { useEffect, useId, useState, type FormEvent } from 'react'
import { useSearchParams } from 'react-router'

import { errorMessage } from '@/api/client'
import { useCollection, useCollections, type CollectionSummary } from '@/api/collections'
import { useExplore, type GraphExploration } from '@/api/graphs'
import { CollectionPicker } from '@/components/collection-picker'
import { EmptyState } from '@/components/empty-state'
import { PageHeader } from '@/components/page-header'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { Label } from '@/components/ui/label'
import { Skeleton } from '@/components/ui/skeleton'
import { Spinner } from '@/components/ui/spinner'
import { Textarea } from '@/components/ui/textarea'
import { plural } from '@/lib/format'

import { ExplorationResult } from './exploration-result'

const DESCRIPTION =
  'Map the passages of a collection around a concept or a question: how they link, and which ones three selection methods agree on.'

function defaultCollection(collections: CollectionSummary[]): string | undefined {
  return (collections.find((c) => !c.is_public) ?? collections[0])?.id
}

/** Seconds since `running` turned true, while it stays true. */
function useElapsed(running: boolean) {
  const [elapsed, setElapsed] = useState(0)
  useEffect(() => {
    if (!running) return
    const start = Date.now()
    const timer = window.setInterval(() => setElapsed(Math.round((Date.now() - start) / 1000)), 1000)
    return () => {
      window.clearInterval(timer)
      setElapsed(0)
    }
  }, [running])
  return elapsed
}

export function GraphsPage() {
  const collections = useCollections()
  const [params, setParams] = useSearchParams()
  const explore = useExplore()
  const ids = { picker: useId(), prompt: useId() }
  const [prompt, setPrompt] = useState('')
  const [result, setResult] = useState<{ exploration: GraphExploration; label: string } | null>(null)

  const list = collections.data ?? []
  const requested = params.get('collection')
  const collection =
    list.find((c) => c.id === requested) ?? list.find((c) => c.id === defaultCollection(list))
  const detail = useCollection(collection?.id)
  const elapsed = useElapsed(explore.isPending)
  const canExplore = Boolean(collection && prompt.trim() && !explore.isPending)

  const submit = (event?: FormEvent) => {
    event?.preventDefault()
    if (!canExplore || !collection) return
    explore.mutate(
      { collection: collection.id, prompt: prompt.trim() },
      { onSuccess: (exploration) => setResult({ exploration, label: collection.label }) },
    )
  }

  const header = <PageHeader title="Explore graphs" description={DESCRIPTION} />

  if (collections.isError) {
    return (
      <div className="space-y-8">
        {header}
        <EmptyState icon={ServerOff} title="Collections unavailable">
          {errorMessage(collections.error)}
        </EmptyState>
      </div>
    )
  }
  if (!collections.data) {
    return (
      <div className="space-y-8">
        {header}
        <Skeleton className="h-48" />
      </div>
    )
  }
  if (list.length === 0) {
    return (
      <div className="space-y-8">
        {header}
        <EmptyState icon={FolderOpen} title="No collection to explore yet">
          Add documents from Enrich corpus first.
        </EmptyState>
      </div>
    )
  }

  const chunkCount = detail.data?.chunk_count

  return (
    <div className="space-y-8">
      {header}
      <Card>
        <CardContent>
          <form onSubmit={submit} className="space-y-5">
            <div className="flex flex-wrap items-center gap-3">
              <Label htmlFor={ids.picker} className="text-muted-foreground">
                Explore
              </Label>
              <CollectionPicker
                id={ids.picker}
                collections={list}
                value={collection?.id}
                onChange={(id) => setParams({ collection: id })}
              />
              {chunkCount !== undefined && chunkCount !== null ? (
                <span className="font-mono text-xs text-muted-foreground">
                  {plural(chunkCount, 'passage')} indexed
                </span>
              ) : null}
            </div>
            <div className="space-y-2">
              <Label htmlFor={ids.prompt} className="sr-only">
                What to explore
              </Label>
              <Textarea
                id={ids.prompt}
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                onKeyDown={(event) => {
                  // Enter explores; Shift+Enter goes to a new line.
                  if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault()
                    submit()
                  }
                }}
                placeholder="A concept, a question or an assertion, e.g. What is intellectual humility?"
                rows={2}
                maxLength={2000}
                className="min-h-20 resize-y text-base"
              />
            </div>
            <div className="flex flex-wrap items-center justify-between gap-4">
              <p className="text-sm text-muted-foreground" role="status">
                {explore.isPending
                  ? `Building the knowledge graph… ${elapsed} s. This can take a minute.`
                  : null}
              </p>
              <Button type="submit" size="lg" disabled={!canExplore}>
                {explore.isPending ? <Spinner /> : <Network />}
                Generate graph
              </Button>
            </div>
          </form>
        </CardContent>
      </Card>

      {explore.isError ? (
        <Alert variant="destructive">
          <AlertDescription>{errorMessage(explore.error)}</AlertDescription>
        </Alert>
      ) : null}

      {result ? (
        <ExplorationResult
          key={result.exploration.id}
          exploration={result.exploration}
          collectionLabel={result.label}
        />
      ) : null}
    </div>
  )
}
