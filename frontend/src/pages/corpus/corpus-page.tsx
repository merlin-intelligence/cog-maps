import { CircleCheck, FolderOpen, ServerOff, TriangleAlert } from 'lucide-react'
import { useId, useState, type ReactNode } from 'react'
import { useSearchParams } from 'react-router'

import { errorMessage } from '@/api/client'
import { useCollections, type CollectionSummary } from '@/api/collections'
import { useCorpusAnalysis, wordcloudUrl, type CorpusAnalysis } from '@/api/corpus'
import { CollectionPicker } from '@/components/collection-picker'
import { EmptyState } from '@/components/empty-state'
import { PageHeader } from '@/components/page-header'
import { StatTile } from '@/components/stat-tile'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Label } from '@/components/ui/label'
import { Skeleton } from '@/components/ui/skeleton'
import { Spinner } from '@/components/ui/spinner'
import { formatNumber, plural } from '@/lib/format'

import { LengthChart } from './length-chart'
import { TopicMap } from './topic-map'

const DESCRIPTION =
  'The shape of a collection: its formats and sizes, the words it uses most, its topics and its near-duplicates.'

function defaultCollection(collections: CollectionSummary[]): string | undefined {
  return (collections.find((c) => !c.is_public) ?? collections[0])?.id
}

function Section({ title, note, children }: { title: string; note?: ReactNode; children: ReactNode }) {
  return (
    <section aria-label={title} className="space-y-4 rounded-xl border bg-card p-5 sm:p-6">
      <header className="space-y-1">
        <h2 className="font-heading text-xl font-bold">{title}</h2>
        {note ? <p className="text-sm text-muted-foreground">{note}</p> : null}
      </header>
      {children}
    </section>
  )
}

/** Documents per format, as bars with their count. */
function TypeBars({ types }: { types: CorpusAnalysis['types'] }) {
  const largest = Math.max(...types.map((t) => t.count), 1)
  return (
    <ul className="space-y-2" aria-label="Documents per format">
      {[...types]
        .sort((a, b) => b.count - a.count)
        .map((t) => (
          <li
            key={t.type}
            className="grid grid-cols-[4.5rem_minmax(0,1fr)_3.5rem] items-center gap-3 text-sm"
          >
            <span className="font-mono text-xs">{t.type}</span>
            <span className="h-2.5 overflow-hidden rounded-r bg-muted">
              <span
                className="block h-full rounded-r bg-primary"
                style={{ width: `${(t.count / largest) * 100}%` }}
              />
            </span>
            <span className="text-right font-mono tabular-nums">{formatNumber(t.count)}</span>
          </li>
        ))}
    </ul>
  )
}

function WordCloud({ collection }: { collection: string }) {
  const [state, setState] = useState<'loading' | 'ready' | 'failed'>('loading')
  return (
    <div className="relative min-h-40">
      {state === 'loading' ? (
        <div
          className="absolute inset-0 flex items-center justify-center gap-2 text-sm text-muted-foreground"
          role="status"
        >
          <Spinner />
          Drawing the word cloud…
        </div>
      ) : null}
      {state === 'failed' ? (
        <p className="text-sm text-muted-foreground">The word cloud could not be drawn.</p>
      ) : (
        <img
          src={wordcloudUrl(collection)}
          alt="Word cloud of the collection: the most frequent words, larger the more frequent."
          className="mx-auto w-full max-w-4xl"
          onLoad={() => setState('ready')}
          onError={() => setState('failed')}
        />
      )}
    </div>
  )
}

function Analysis({ analysis }: { analysis: CorpusAnalysis }) {
  const { lengths } = analysis
  return (
    <div className="space-y-6">
      {analysis.analysed < analysis.documents_total ? (
        <Alert>
          <TriangleAlert />
          <AlertDescription>
            This collection has {plural(analysis.documents_total, 'document')}: to keep memory use bounded,
            this analysis covers a random sample of {formatNumber(analysis.analysed)}. Raise
            MAX_ANALYSIS_DOCUMENTS to analyse more at once.
          </AlertDescription>
        </Alert>
      ) : null}
      {analysis.missing_vectors > 0 ? (
        <Alert>
          <TriangleAlert />
          <AlertDescription>
            {plural(analysis.missing_vectors, 'document has', 'documents have')} no stored embedding: left out
            of the topics and near-duplicates.
          </AlertDescription>
        </Alert>
      ) : null}

      <Section title="Inventory">
        <div className="grid gap-6 md:grid-cols-[minmax(0,16rem)_minmax(0,1fr)]">
          <div className="grid grid-cols-2 gap-3 md:grid-cols-1">
            <StatTile label="Documents" value={formatNumber(analysis.analysed)} />
            <StatTile label="Formats" value={formatNumber(analysis.types.length)} />
          </div>
          <TypeBars types={analysis.types} />
        </div>
      </Section>

      <Section title="Document sizes" note="In characters of extracted text.">
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <StatTile label="Mean" value={formatNumber(Math.round(lengths.mean))} />
          <StatTile label="Standard deviation" value={formatNumber(Math.round(lengths.std))} />
          <StatTile label="Shortest" value={formatNumber(Math.round(lengths.min))} />
          <StatTile label="Longest" value={formatNumber(Math.round(lengths.max))} />
        </div>
        <LengthChart documents={analysis.documents} mean={lengths.mean} />
      </Section>

      <Section title="Word cloud" note="The most frequent words, French and English stop words left out.">
        {analysis.has_wordcloud ? (
          <WordCloud collection={analysis.collection} />
        ) : (
          <p className="text-sm text-muted-foreground">No text to draw a word cloud from.</p>
        )}
      </Section>

      <Section
        title="Topics"
        note="Documents clustered by meaning (k-means on their embeddings, k chosen by silhouette); each cluster named by its most characteristic words."
      >
        {analysis.topics ? (
          <>
            <p className="text-sm">
              <strong>{plural(analysis.topics.k, 'cluster')}</strong>, silhouette score{' '}
              <strong className="font-mono">{analysis.topics.silhouette.toFixed(3)}</strong>{' '}
              <span className="text-muted-foreground">(from −1 to 1: the higher, the better separated).</span>
            </p>
            <TopicMap documents={analysis.documents} topics={analysis.topics} />
          </>
        ) : (
          <p className="text-sm text-muted-foreground">
            Not enough documents with an embedding to cluster: at least 3 are needed.
          </p>
        )}
      </Section>

      <Section
        title="Near-duplicates"
        note={`Pairs of documents whose embeddings are at least ${analysis.near_duplicate_threshold} similar (cosine).`}
      >
        {analysis.near_duplicates.length === 0 ? (
          <p className="flex items-center gap-2 text-sm text-muted-foreground">
            <CircleCheck className="size-4 text-primary" aria-hidden />
            No near-duplicates: the documents are well differentiated.
          </p>
        ) : (
          <ul className="space-y-2" aria-label="Near-duplicate pairs">
            {analysis.near_duplicates.map((pair, i) => (
              <li
                key={`${pair.a}-${pair.b}-${i}`}
                className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 rounded-lg border bg-background px-4 py-3 text-sm"
              >
                <span className="min-w-0">
                  <span className="font-medium">{pair.a}</span>
                  <span className="mx-2 text-muted-foreground" aria-label="and">
                    ↔
                  </span>
                  <span className="font-medium">{pair.b}</span>
                </span>
                <span className="font-mono tabular-nums">{pair.score.toFixed(3)}</span>
              </li>
            ))}
          </ul>
        )}
      </Section>
    </div>
  )
}

export function CorpusPage() {
  const collections = useCollections()
  const [params, setParams] = useSearchParams()
  const pickerId = useId()
  const list = collections.data ?? []
  const requested = params.get('collection')
  const collection =
    list.find((c) => c.id === requested) ?? list.find((c) => c.id === defaultCollection(list))
  const analysis = useCorpusAnalysis(collection?.id)

  const header = <PageHeader title="Analyse corpus" description={DESCRIPTION} />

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
        <EmptyState icon={FolderOpen} title="No collection to analyse yet">
          Add documents from Enrich corpus first.
        </EmptyState>
      </div>
    )
  }

  return (
    <div className="space-y-8">
      {header}
      <div className="flex flex-wrap items-center gap-3">
        <Label htmlFor={pickerId} className="text-muted-foreground">
          Analyse
        </Label>
        <CollectionPicker
          id={pickerId}
          collections={list}
          value={collection?.id}
          onChange={(id) => setParams({ collection: id })}
        />
      </div>

      {analysis.isError ? (
        <Alert variant="destructive">
          <AlertDescription>{errorMessage(analysis.error)}</AlertDescription>
        </Alert>
      ) : !analysis.data ? (
        <div className="space-y-4">
          <p className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
            <Spinner />
            Rebuilding the documents from their passages and analysing them…
          </p>
          <Skeleton className="h-40" />
          <Skeleton className="h-72" />
        </div>
      ) : analysis.data.analysed === 0 ? (
        <EmptyState icon={FolderOpen} title="This collection is empty">
          Add documents from Enrich corpus first.
        </EmptyState>
      ) : (
        <Analysis key={analysis.data.collection} analysis={analysis.data} />
      )}
    </div>
  )
}
