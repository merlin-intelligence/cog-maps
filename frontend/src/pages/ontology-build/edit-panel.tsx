import { Check, CircleAlert, Copy, RotateCcw, Send, SquarePen, Undo2, X } from 'lucide-react'
import { useId, useState } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import {
  useChatAction,
  useEditChat,
  useResetChat,
  useStartCopy,
  type BuildOntology,
  type EditChange,
  type EditTurn,
  type OntologyBuildState,
} from '@/api/building'
import { errorMessage } from '@/api/client'
import { useOntologies, useSearchModel } from '@/api/ontologies'
import { ConfirmDialog } from '@/components/confirm-dialog'
import { JobLog } from '@/components/job-log'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { Skeleton } from '@/components/ui/skeleton'
import { Spinner } from '@/components/ui/spinner'
import { Textarea } from '@/components/ui/textarea'
import { cn } from 'cn'

import { JobSection } from './job-section'
import { CHANGE_STATUS, ontologyName, sourceLabel } from './model'
import { NameField } from './name-field'

type CopyFormProps = {
  collection: string
  /** The ontology chosen at the top: the one copied. */
  ontology: BuildOntology
  onStarted: (ontologyId: string) => void
}

/** Copy the chosen ontology into a new one, to change the copy by chatting with an agent. */
export function CopyForm({ collection, ontology, onStarted }: CopyFormProps) {
  const start = useStartCopy(collection)
  const [name, setName] = useState('')

  if (!ontology.has_content)
    return (
      <p className="text-sm text-muted-foreground">
        This ontology has no content yet: build it before editing a copy of it.
      </p>
    )
  const named = name.trim() !== ''
  return (
    <div className="space-y-6">
      <p className="text-sm text-muted-foreground">
        <span className="font-medium text-foreground">{ontologyName(ontology)}</span> is copied, with its
        source chunks and semantic index, and left unchanged. Then you change the copy by chatting with an
        agent: ask it for a review or for changes. It proposes each change with its reason, grounded in the
        source chunks, and you pick those to apply.
      </p>
      <NameField value={name} onChange={setName} hint="The copy, which the chat changes." />
      {start.error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{errorMessage(start.error)}</AlertDescription>
        </Alert>
      ) : null}
      <div className="flex flex-wrap items-center justify-between gap-3 border-t pt-4">
        <p className="text-sm text-muted-foreground">
          {named ? 'Creates the copy, then opens the chat.' : 'Name the copy to create it.'}
        </p>
        <Button
          disabled={!named || start.isPending}
          onClick={() =>
            start.mutate(
              { name: name.trim(), source: { collection, id: ontology.id } },
              { onSuccess: (job) => onStarted(job.ontology_id) },
            )
          }
        >
          {start.isPending ? <Spinner /> : <Copy />}
          Create the copy
        </Button>
      </div>
    </div>
  )
}

function StatusBadge({ change }: { change: EditChange }) {
  const { label, variant } = CHANGE_STATUS[change.status]
  return <Badge variant={variant}>{label}</Badge>
}

/** The last turn's proposals: pick those to apply, or drop them all. */
function Proposals({
  turn,
  disabled,
  onApply,
  onDiscard,
}: {
  turn: EditTurn
  disabled: boolean
  onApply: (ids: number[]) => void
  onDiscard: () => void
}) {
  const proposed = turn.changes.filter((c) => c.status === 'proposed')
  const [picked, setPicked] = useState(() => new Set(proposed.map((c) => c.id)))
  return (
    <div className="space-y-2">
      <p className="text-sm font-medium">
        {proposed.length} proposed {proposed.length === 1 ? 'change' : 'changes'}: pick those to apply.
      </p>
      <ul className="divide-y rounded-lg border bg-background">
        {proposed.map((change) => (
          <li key={change.id}>
            <label className="flex cursor-pointer gap-3 px-3 py-2 hover:bg-accent/60">
              <input
                type="checkbox"
                checked={picked.has(change.id)}
                onChange={(e) => {
                  const next = new Set(picked)
                  if (e.target.checked) next.add(change.id)
                  else next.delete(change.id)
                  setPicked(next)
                }}
                className="mt-0.5 size-4 shrink-0 accent-primary"
              />
              <span className="min-w-0 space-y-0.5">
                <span className="block font-mono text-xs break-words">{change.description}</span>
                {change.reason ? (
                  <span className="block text-sm text-muted-foreground">{change.reason}</span>
                ) : null}
              </span>
            </label>
          </li>
        ))}
      </ul>
      <div className="flex flex-wrap gap-2">
        <Button size="sm" disabled={disabled || picked.size === 0} onClick={() => onApply([...picked])}>
          <Check />
          Apply {picked.size} {picked.size === 1 ? 'change' : 'changes'}
        </Button>
        <Button size="sm" variant="outline" disabled={disabled} onClick={onDiscard}>
          <X />
          Discard all
        </Button>
      </div>
      <p className="text-xs text-muted-foreground">
        The ontology is backed up first: the changes can be undone.
      </p>
    </div>
  )
}

/** What became of a turn's changes. */
function Changes({ turn }: { turn: EditTurn }) {
  return (
    <ul className="divide-y rounded-lg border bg-background">
      {turn.changes.map((change) => (
        <li key={change.id} className="flex flex-wrap items-start justify-between gap-2 px-3 py-2">
          <span className="min-w-0 flex-1 space-y-0.5">
            <span className="block font-mono text-xs break-words">{change.description}</span>
            {change.result && change.status === 'failed' ? (
              <span className="block text-sm text-destructive">{change.result}</span>
            ) : change.reason ? (
              <span className="block text-sm text-muted-foreground">{change.reason}</span>
            ) : null}
          </span>
          <StatusBadge change={change} />
        </li>
      ))}
    </ul>
  )
}

function Bubble({ who, children }: { who: 'user' | 'agent'; children: React.ReactNode }) {
  return (
    <div className={cn('flex', who === 'user' ? 'justify-end' : 'justify-start')}>
      <div
        className={cn(
          'max-w-full space-y-3 rounded-xl px-4 py-3 sm:max-w-[85%]',
          who === 'user' ? 'bg-primary/10' : 'border bg-card',
        )}
      >
        {children}
      </div>
    </div>
  )
}

/** The conversation with the editing agent: requests, proposals to pick from, results. */
function EditChat({ collection, ontology }: { collection: string; ontology: BuildOntology }) {
  const inputId = useId()
  const chat = useEditChat(collection, ontology.id)
  const act = useChatAction(collection, ontology.id)
  const reset = useResetChat(collection, ontology.id)
  const model = useSearchModel()
  const [request, setRequest] = useState('')

  if (chat.error)
    return (
      <Alert variant="destructive">
        <CircleAlert />
        <AlertDescription>{errorMessage(chat.error)}</AlertDescription>
      </Alert>
    )
  if (!chat.data) return <Skeleton className="h-40 rounded-xl" role="status" aria-label="Loading" />

  const { turns, running, log, error } = chat.data
  const working = Boolean(running) || act.isPending
  const problem = model.data?.problem
  const last = turns.length - 1
  const send = () => {
    const text = request.trim()
    if (!text || working || problem) return
    act.mutate({ kind: 'ask', request: text }, { onSuccess: () => setRequest('') })
  }

  return (
    <section aria-label="Chat" className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="flex items-center gap-2 font-medium">
          <SquarePen className="size-4 text-muted-foreground" aria-hidden />
          Edit with the agent
        </h3>
        {turns.length ? (
          <ConfirmDialog
            trigger={
              <Button variant="ghost" size="sm" disabled={working}>
                <RotateCcw />
                New conversation
              </Button>
            }
            title="Start a new conversation?"
            description={<p>The agent forgets this conversation. The ontology stays as it is.</p>}
            confirmLabel="Start over"
            destructive={false}
            onConfirm={() => reset.mutateAsync()}
          />
        ) : null}
      </div>
      {turns.length === 0 && !running ? (
        <p className="text-sm text-muted-foreground">
          E.g. “review the class hierarchy and point out what looks wrong”, “merge Vehicle and Car”, “the
          definition of X is too vague: rewrite it from the sources”, “add that a contract is signed by a
          party”. The agent proposes; nothing changes until you apply.
        </p>
      ) : null}

      <ol className="space-y-4" aria-label="Conversation">
        {turns.map((turn, i) => (
          <li key={i} className="space-y-3">
            <Bubble who="user">
              <p className="text-sm whitespace-pre-wrap">{turn.request}</p>
            </Bubble>
            <Bubble who="agent">
              <article aria-label="Agent's answer" className="answer-prose text-sm">
                <Markdown remarkPlugins={[remarkGfm]}>{turn.answer}</Markdown>
              </article>
              {i === last && turn.changes.some((c) => c.status === 'proposed') ? (
                <Proposals
                  key={turns.length}
                  turn={turn}
                  disabled={working || ontology.busy}
                  onApply={(ids) => act.mutate({ kind: 'apply', changes: ids })}
                  onDiscard={() => act.mutate({ kind: 'discard' })}
                />
              ) : turn.changes.length ? (
                <Changes turn={turn} />
              ) : null}
              {turn.undoable ? (
                <ConfirmDialog
                  trigger={
                    <Button variant="outline" size="sm" disabled={working || ontology.busy}>
                      <Undo2 />
                      Undo these changes
                    </Button>
                  }
                  title="Undo these changes?"
                  description={
                    <p>
                      The ontology goes back to how it was before them, and its semantic index is rebuilt.
                    </p>
                  }
                  confirmLabel="Undo"
                  onConfirm={() => act.mutateAsync({ kind: 'undo' })}
                />
              ) : null}
              {turn.tool_log.length ? (
                <details className="text-sm">
                  <summary className="cursor-pointer text-muted-foreground">
                    What the agent looked at ({turn.tool_log.length})
                  </summary>
                  <pre className="mt-2 max-h-60 overflow-auto rounded-md border bg-background p-2 font-mono text-xs whitespace-pre-wrap">
                    {turn.tool_log.join('\n')}
                  </pre>
                </details>
              ) : null}
            </Bubble>
          </li>
        ))}
        {running === 'ask' && chat.data.request ? (
          <li>
            <Bubble who="user">
              <p className="text-sm whitespace-pre-wrap">{chat.data.request}</p>
            </Bubble>
          </li>
        ) : null}
      </ol>

      {running ? (
        <div className="space-y-2 rounded-lg border bg-background p-3" role="status">
          <p className="flex items-center gap-2 text-sm">
            <Spinner />
            {running === 'ask'
              ? 'The agent is reading the ontology and its sources…'
              : running === 'apply'
                ? 'Applying the changes…'
                : 'Undoing the changes and rebuilding the semantic index…'}
          </p>
          <JobLog lines={log.map((message, id) => ({ id, message }))} open label="Agent log" />
        </div>
      ) : null}
      {error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      ) : null}
      {act.error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{errorMessage(act.error)}</AlertDescription>
        </Alert>
      ) : null}
      {problem ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{problem}</AlertDescription>
        </Alert>
      ) : null}

      <form
        className="space-y-2"
        onSubmit={(e) => {
          e.preventDefault()
          send()
        }}
      >
        <Label htmlFor={inputId} className="sr-only">
          Ask for a review or a change
        </Label>
        <Textarea
          id={inputId}
          value={request}
          onChange={(e) => setRequest(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
              e.preventDefault()
              send()
            }
          }}
          rows={3}
          placeholder="Ask for a review or a change…"
        />
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-xs text-muted-foreground">
            Ctrl+Enter to send.
            {model.data && !problem ? (
              <>
                {' '}
                Agent: <span className="font-mono">{model.data.model}</span>.
              </>
            ) : null}
            {turns.at(-1)?.changes.some((c) => c.status === 'proposed')
              ? ' Sending drops the proposals not applied.'
              : ''}
          </p>
          <Button type="submit" disabled={!request.trim() || working || Boolean(problem)}>
            {act.isPending && act.variables?.kind === 'ask' ? <Spinner /> : <Send />}
            Send
          </Button>
        </div>
      </form>
    </section>
  )
}

/** A copy to edit: where it was copied from, the copy run, then the chat to change it. */
export function EditPanel({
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
  // The chat only changes copies: any other ontology is copied first.
  if (ontology.origin !== 'edit')
    return <CopyForm collection={collection} ontology={ontology} onStarted={onStarted} />
  return <CopyChat collection={collection} ontology={ontology} state={state} />
}

function CopyChat({
  collection,
  ontology,
  state,
}: {
  collection: string
  ontology: BuildOntology
  state: OntologyBuildState
}) {
  const job = state.jobs.edit
  const options = (job?.options ?? {}) as Record<string, string>
  const ontologies = useOntologies()
  return (
    <div className="space-y-6">
      {job ? (
        <p className="text-sm text-muted-foreground">
          Copy of{' '}
          <span className="font-medium text-foreground">
            {sourceLabel(ontologies.data, options.source_collection ?? '', options.source ?? '')}
          </span>
          , changed in the chat below. Builds don’t extend it: refine it with the reasoning too.
        </p>
      ) : null}
      {job && job.status !== 'done' ? (
        <JobSection
          key={job.id}
          jobId={job.id}
          failureHint="Delete this ontology from the Manage page to copy again."
        />
      ) : null}
      {job?.status === 'done' ? <EditChat collection={collection} ontology={ontology} /> : null}
    </div>
  )
}
