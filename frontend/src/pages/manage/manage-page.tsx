import { FolderOpen, Globe, Lock, ServerOff } from 'lucide-react'
import { useEffect, useId } from 'react'
import { useSearchParams } from 'react-router'

import { errorMessage } from '@/api/client'
import {
  useCollection,
  useCollections,
  type CollectionDetail,
  type CollectionSummary,
} from '@/api/collections'
import { useMe } from '@/api/queries'
import { CollectionPicker } from '@/components/collection-picker'
import { EmptyState } from '@/components/empty-state'
import { PageHeader } from '@/components/page-header'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Label } from '@/components/ui/label'
import { Skeleton } from '@/components/ui/skeleton'
import { isIsoDate, plural } from '@/lib/format'

import { DeleteEverything } from './delete-everything'
import { DocumentsPanel } from './documents-panel'
import { OntologiesPanel } from './ontologies-panel'
import { SeedsPanel } from './seeds-panel'

const DESCRIPTION = 'Review your collections, and delete their documents, their ontologies, or everything.'

/** The user's first own collection, else the first public one. */
function defaultCollection(collections: CollectionSummary[]): string | undefined {
  return (collections.find((c) => !c.is_public) ?? collections[0])?.id
}

export function ManagePage() {
  const me = useMe()
  const collections = useCollections()
  const [params, setParams] = useSearchParams()
  const pickerId = useId()

  const list = collections.data ?? []
  const requested = params.get('collection')
  const selected = list.some((c) => c.id === requested) ? requested! : defaultCollection(list)
  const dateParam = params.get('date')
  const date = isIsoDate(dateParam) ? dateParam : undefined
  const detail = useCollection(selected)

  /** Changes the URL's search params, keeping the others. */
  const setParam = (key: 'collection' | 'date', value: string | undefined, replace = false) =>
    setParams(
      (current) => {
        const next = new URLSearchParams(current)
        if (value) next.set(key, value)
        else next.delete(key)
        return next
      },
      { replace },
    )

  // Keep the URL on a collection that exists (first visit, or the one in it was deleted).
  useEffect(() => {
    if (collections.data && selected !== (requested ?? undefined)) {
      setParams(
        (current) => {
          const next = new URLSearchParams(current)
          if (selected) next.set('collection', selected)
          else next.delete('collection')
          // A day of the collection that was asked for means nothing in another one.
          if (requested !== null) next.delete('date')
          return next
        },
        { replace: true },
      )
    }
  }, [collections.data, requested, selected, setParams])

  const header = <PageHeader title="Manage" description={DESCRIPTION} />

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
        <Skeleton className="h-9 w-72" />
        <Skeleton className="h-64" />
      </div>
    )
  }

  return (
    <div className="space-y-8">
      {header}
      {list.length === 0 ? (
        <EmptyState icon={FolderOpen} title="No collection yet">
          Collections are created when you add documents, from Enrich corpus.
        </EmptyState>
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-3">
            <Label htmlFor={pickerId} className="sr-only">
              Collection
            </Label>
            <CollectionPicker
              id={pickerId}
              collections={list}
              value={selected}
              onChange={(id) => {
                // A day of one collection means nothing in another.
                setParams((current) => {
                  const next = new URLSearchParams(current)
                  next.set('collection', id)
                  next.delete('date')
                  return next
                })
              }}
            />
            {detail.data ? <CollectionFacts collection={detail.data} /> : null}
          </div>
          {detail.isError ? (
            <Alert variant="destructive">
              <AlertDescription>{errorMessage(detail.error)}</AlertDescription>
            </Alert>
          ) : detail.data ? (
            <>
              <DeleteEverything
                collection={detail.data}
                onDeleted={() =>
                  setParams(
                    (current) => {
                      const next = new URLSearchParams(current)
                      next.delete('collection')
                      next.delete('date')
                      return next
                    },
                    { replace: true },
                  )
                }
              />
              <CollectionPanels
                collection={detail.data}
                date={date}
                onDateChange={(value) => setParam('date', value)}
              />
            </>
          ) : (
            <Skeleton className="h-64" />
          )}
        </>
      )}
      {me.data?.is_admin ? <SeedsPanel /> : null}
    </div>
  )
}

/** Public or private, and its size, next to the picker. */
function CollectionFacts({ collection }: { collection: CollectionDetail }) {
  const { is_public, chunk_count, ontologies, ontologies_known } = collection
  return (
    <div className="flex flex-wrap items-center gap-2 text-sm text-muted-foreground">
      <Badge variant="outline" className="gap-1">
        {is_public ? <Globe aria-hidden /> : <Lock aria-hidden />}
        {is_public ? 'Public' : 'Private'}
      </Badge>
      {chunk_count !== null ? <span>{plural(chunk_count, 'chunk')}</span> : null}
      {ontologies_known ? (
        <>
          <span aria-hidden>·</span>
          <span>{plural(ontologies.length, 'ontology', 'ontologies')}</span>
        </>
      ) : null}
    </div>
  )
}

type CollectionPanelsProps = {
  collection: CollectionDetail
  date: string | undefined
  onDateChange: (date: string | undefined) => void
}

function CollectionPanels({ collection, date, onDateChange }: CollectionPanelsProps) {
  return (
    <>
      <DocumentsPanel collection={collection} date={date} onDateChange={onDateChange} />
      <OntologiesPanel collection={collection} />
    </>
  )
}
