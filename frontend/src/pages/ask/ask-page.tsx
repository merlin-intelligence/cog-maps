import { CornerDownLeft, FolderOpen, ServerOff } from 'lucide-react'
import { useEffect, useId, useRef, useState, type FormEvent } from 'react'
import { useSearchParams } from 'react-router'

import { useAsk, useStreamAnswer } from '@/api/ask'
import { errorMessage } from '@/api/client'
import { useCollections, type CollectionSummary } from '@/api/collections'
import { useSettings } from '@/api/queries'
import { CollectionPicker } from '@/components/collection-picker'
import { EmptyState } from '@/components/empty-state'
import { LlmImpactsFooter } from '@/components/llm-impacts-footer'
import { PageHeader } from '@/components/page-header'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { Label } from '@/components/ui/label'
import { Skeleton } from '@/components/ui/skeleton'
import { Slider } from '@/components/ui/slider'
import { Spinner } from '@/components/ui/spinner'
import { Textarea } from '@/components/ui/textarea'

import { Exchange } from './exchange'
import type { ExchangeState } from './exchange-state'

const DESCRIPTION =
  'Ask your corpus a question: the answer is written from passages found by similarity and by graph analysis.'

function defaultCollection(collections: CollectionSummary[]): string | undefined {
  return (collections.find((c) => !c.is_public) ?? collections[0])?.id
}

export function AskPage() {
  const collections = useCollections()
  const settings = useSettings()
  const [params, setParams] = useSearchParams()
  const ask = useAsk()
  const streamAnswer = useStreamAnswer()
  // Answers being written: leaving the page closes their connections, which stops the model.
  const writing = useRef(new Map<string, AbortController>())
  useEffect(() => {
    const controllers = writing.current
    return () => controllers.forEach((controller) => controller.abort())
  }, [])
  const ids = { picker: useId(), question: useId(), similar: useId(), graph: useId() }

  const [question, setQuestion] = useState('')
  const [numSimilar, setNumSimilar] = useState(5)
  const [numGraph, setNumGraph] = useState(5)
  const [exchanges, setExchanges] = useState<ExchangeState[]>([])

  const list = collections.data ?? []
  const requested = params.get('collection')
  const collection =
    list.find((c) => c.id === requested) ?? list.find((c) => c.id === defaultCollection(list))
  const busy = exchanges.some((e) => e.status === 'searching' || e.status === 'answering')
  const llmReady = settings.data?.llm_ready ?? true
  const canAsk = Boolean(collection && question.trim() && numSimilar + numGraph > 0 && llmReady && !busy)

  const update = (key: string, change: Partial<ExchangeState>) =>
    setExchanges((current) => current.map((e) => (e.key === key ? { ...e, ...change } : e)))

  const runAnswer = async (key: string, questionId: string) => {
    update(key, { status: 'answering', answer: undefined, error: undefined })
    const controller = new AbortController()
    writing.current.set(key, controller)
    try {
      const done = await streamAnswer(questionId, {
        onText: (answer) => update(key, { answer }),
        signal: controller.signal,
      })
      update(key, { status: 'done', answer: done.answer, model: done.model })
    } catch (error) {
      // A failed answer is not kept, even in part: it may stop mid-sentence.
      update(key, { status: 'failed', answer: undefined, error: errorMessage(error) })
    } finally {
      writing.current.delete(key)
    }
  }

  const submit = async (event?: FormEvent) => {
    event?.preventDefault()
    if (!canAsk || !collection) return
    const key = crypto.randomUUID()
    const text = question.trim()
    setExchanges((current) => [
      { key, question: text, collectionLabel: collection.label, status: 'searching' },
      ...current,
    ])
    setQuestion('')
    try {
      const context = await ask.mutateAsync({
        collection: collection.id,
        question: text,
        num_similar: numSimilar,
        num_graph: numGraph,
      })
      update(key, { context })
      await runAnswer(key, context.id)
    } catch (error) {
      update(key, { status: 'failed', error: errorMessage(error) })
    }
  }

  const header = <PageHeader title="Ask" description={DESCRIPTION} />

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
        <Skeleton className="h-56" />
      </div>
    )
  }
  if (list.length === 0) {
    return (
      <div className="space-y-8">
        {header}
        <EmptyState icon={FolderOpen} title="No collection to ask yet">
          Add documents from Enrich corpus first.
        </EmptyState>
      </div>
    )
  }

  return (
    <div className="space-y-8">
      {header}
      <Card>
        <CardContent>
          <form onSubmit={(event) => void submit(event)} className="space-y-5">
            <div className="flex flex-wrap items-center gap-3">
              <Label htmlFor={ids.picker} className="text-muted-foreground">
                Ask
              </Label>
              <CollectionPicker
                id={ids.picker}
                collections={list}
                value={collection?.id}
                onChange={(id) => setParams({ collection: id })}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor={ids.question} className="sr-only">
                Your question
              </Label>
              <Textarea
                id={ids.question}
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={(event) => {
                  // Enter asks; Shift+Enter goes to a new line.
                  if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault()
                    void submit()
                  }
                }}
                placeholder="e.g. What is intellectual humility?"
                rows={3}
                maxLength={4000}
                className="min-h-24 resize-y text-base"
              />
            </div>
            <div className="flex flex-wrap items-end justify-between gap-6">
              <div className="grid flex-1 gap-5 sm:max-w-xl sm:grid-cols-2">
                <ChunkSlider
                  id={ids.similar}
                  label="Similar passages"
                  hint="Closest in meaning to the question"
                  value={numSimilar}
                  onChange={setNumSimilar}
                />
                <ChunkSlider
                  id={ids.graph}
                  label="Graph passages"
                  hint="Added by graph analysis of the corpus"
                  value={numGraph}
                  onChange={setNumGraph}
                />
              </div>
              <Button type="submit" size="lg" disabled={!canAsk}>
                {busy ? <Spinner /> : <CornerDownLeft />}
                Ask
              </Button>
            </div>
            {numSimilar + numGraph === 0 ? (
              <p className="text-sm text-destructive">Use at least one passage, similar or from the graph.</p>
            ) : null}
          </form>
        </CardContent>
      </Card>

      {!llmReady ? (
        <Alert variant="destructive">
          <AlertDescription>
            No language model is available to answer. Pick a provider and a model in Settings (account menu).
          </AlertDescription>
        </Alert>
      ) : null}

      {exchanges.map((exchange) => (
        <Exchange
          key={exchange.key}
          exchange={exchange}
          onRetry={() => exchange.context && void runAnswer(exchange.key, exchange.context.id)}
        />
      ))}

      <LlmImpactsFooter page="ask" />
    </div>
  )
}

type ChunkSliderProps = {
  id: string
  label: string
  hint: string
  value: number
  onChange: (value: number) => void
}

function ChunkSlider({ id, label, hint, value, onChange }: ChunkSliderProps) {
  return (
    <div className="space-y-2.5">
      <div className="flex items-start justify-between gap-3">
        <div className="space-y-0.5">
          <Label htmlFor={id}>{label}</Label>
          <p className="text-xs text-muted-foreground">{hint}</p>
        </div>
        <span className="font-mono text-sm tabular-nums">{value}</span>
      </div>
      <Slider
        id={id}
        min={0}
        max={20}
        step={1}
        value={[value]}
        onValueChange={([next]) => onChange(next ?? 0)}
        aria-label={label}
      />
    </div>
  )
}
