import { useQueryClient } from '@tanstack/react-query'
import { CircleAlert, CornerDownLeft, RotateCcw } from 'lucide-react'
import { useEffect, useId, useRef, useState, type FormEvent } from 'react'

import { errorMessage } from '@/api/client'
import {
  ontologyKeys,
  SEARCH_PAGE,
  useAskOntology,
  useConversation,
  useResetConversation,
  useSearchModel,
  type OntologySummary,
  type OntologyTurn,
} from '@/api/ontologies'
import { LlmImpactsFooter } from '@/components/llm-impacts-footer'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { Skeleton } from '@/components/ui/skeleton'
import { Spinner } from '@/components/ui/spinner'
import { Textarea } from '@/components/ui/textarea'

import { TurnView } from './turn-view'

type Pending = { question: string; logs: string[]; error?: unknown }

/** The question being answered here: what the agent is doing, as it does it. */
function PendingTurn({ pending }: { pending: Pending }) {
  const last = pending.logs.at(-1)
  return (
    <article className="space-y-4" aria-label={pending.question}>
      <p className="ml-auto w-fit max-w-[85%] rounded-2xl rounded-br-sm bg-accent px-4 py-2.5 whitespace-pre-wrap text-accent-foreground">
        {pending.question}
      </p>
      {pending.error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{errorMessage(pending.error)}</AlertDescription>
        </Alert>
      ) : (
        <div className="space-y-3 rounded-xl border bg-card p-5">
          <p className="flex items-center gap-2 text-sm" role="status">
            <Spinner />
            {last ? 'Searching the ontology…' : 'Starting the agent…'}
          </p>
          {pending.logs.length ? (
            <ol
              aria-label="What the agent does"
              className="max-h-48 space-y-0.5 overflow-y-auto rounded-lg border bg-background p-3 font-mono text-xs text-muted-foreground"
            >
              {pending.logs.map((log, i) => (
                <li key={i} className="break-all">
                  {log}
                </li>
              ))}
            </ol>
          ) : null}
        </div>
      )}
    </article>
  )
}

/** Questions to the ontology's search agent; follow-ups keep the conversation's context. */
export function AskPanel({ ontology }: { ontology: OntologySummary }) {
  const questionId = useId()
  const queryClient = useQueryClient()
  // The model picked in the header.
  const model = useSearchModel()
  const [pending, setPending] = useState<Pending | null>(null)
  const conversation = useConversation(ontology, { poll: pending === null })
  const reset = useResetConversation(ontology)
  const ask = useAskOntology(ontology)
  const [question, setQuestion] = useState('')
  const abort = useRef<AbortController | null>(null)

  // Leaving the page closes the connection; the agent finishes, and its answer is kept.
  useEffect(() => () => abort.current?.abort(), [])

  const elsewhere = !pending && conversation.data?.running
  const busy = Boolean(pending && !pending.error) || Boolean(elsewhere)
  const turns = conversation.data?.turns ?? []
  const usable = Boolean(model.data && !model.data.problem)
  const canAsk = Boolean(question.trim() && usable && !busy)

  const submit = async (event?: FormEvent) => {
    event?.preventDefault()
    if (!canAsk) return
    const asked = question.trim()
    const controller = new AbortController()
    abort.current = controller
    setPending({ question: asked, logs: [] })
    setQuestion('')
    try {
      const turn = await ask(
        { question: asked },
        {
          signal: controller.signal,
          onLog: (log) => setPending((p) => p && { ...p, logs: [...p.logs, log] }),
        },
      )
      queryClient.setQueryData(
        ontologyKeys.conversation(ontology),
        (old: { turns: OntologyTurn[]; running: boolean } | undefined) => ({
          turns: [...(old?.turns ?? []), turn],
          running: false,
        }),
      )
      setPending(null)
    } catch (error) {
      if (controller.signal.aborted) return
      setPending((p) => p && { ...p, error })
      setQuestion(asked)
    }
  }

  return (
    <div className="space-y-6">
      {turns.length ? (
        <div className="flex justify-end">
          <Button
            variant="outline"
            size="sm"
            disabled={busy || reset.isPending}
            onClick={() => reset.mutate(undefined, { onSuccess: () => setPending(null) })}
          >
            <RotateCcw />
            New conversation
          </Button>
        </div>
      ) : null}

      {model.data?.problem ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{model.data.problem}</AlertDescription>
        </Alert>
      ) : null}
      {reset.error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{errorMessage(reset.error)}</AlertDescription>
        </Alert>
      ) : null}
      {conversation.error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{errorMessage(conversation.error)}</AlertDescription>
        </Alert>
      ) : null}

      {conversation.isPending ? (
        <Skeleton className="h-32 rounded-xl" />
      ) : turns.length || pending ? (
        <div className="space-y-8">
          {turns.map((turn, i) => (
            <TurnView key={i} turn={turn} latest={i === turns.length - 1 && !pending} />
          ))}
          {pending ? <PendingTurn pending={pending} /> : null}
        </div>
      ) : (
        <p className="text-sm text-muted-foreground">
          Ask a question: the agent searches the ontology (concepts, relations, SPARQL) and reads the source
          chunks behind it. Follow-up questions keep the conversation&apos;s context.
        </p>
      )}

      {elsewhere ? (
        <p className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
          <Spinner />A question is being answered in this conversation. Its answer shows up here.
        </p>
      ) : null}

      <form onSubmit={(event) => void submit(event)} className="space-y-3">
        <Label htmlFor={questionId} className="sr-only">
          Your question
        </Label>
        <Textarea
          id={questionId}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => {
            // Enter asks; Shift+Enter goes to a new line.
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault()
              void submit()
            }
          }}
          placeholder={
            turns.length ? 'Ask a follow-up question…' : 'e.g. Which classes does this ontology define?'
          }
          rows={2}
          maxLength={4000}
          className="min-h-20 resize-y text-base"
        />
        <div className="flex justify-end">
          <Button type="submit" disabled={!canAsk}>
            {busy ? <Spinner /> : <CornerDownLeft />}
            Ask
          </Button>
        </div>
      </form>

      <LlmImpactsFooter page={SEARCH_PAGE} />
    </div>
  )
}
