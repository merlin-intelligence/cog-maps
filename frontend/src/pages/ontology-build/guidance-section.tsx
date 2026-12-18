import { CircleAlert, RefreshCw, Save, Sparkles, TriangleAlert } from 'lucide-react'
import { useId, useState } from 'react'

import { useDomainGuidance, useUpdateGuidance, type BuildCollection, type DomainMode } from '@/api/building'
import { errorMessage } from '@/api/client'
import { ConfirmDialog } from '@/components/confirm-dialog'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { Spinner } from '@/components/ui/spinner'
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Textarea } from '@/components/ui/textarea'

import { GUIDANCE_KINDS } from './model'

const dateFormat = new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium', timeStyle: 'short' })

/** A text to edit and save; `saved` is what is on the server. Remounted (key) when that changes. */
function GuidelinesEditor({
  label,
  saved,
  initial,
  pending,
  onSave,
}: {
  label: string
  saved: string | null
  initial: string
  pending: boolean
  onSave: (text: string) => void
}) {
  const id = useId()
  const [text, setText] = useState(initial)
  const changed = text !== (saved ?? '')
  return (
    <form
      className="space-y-2"
      onSubmit={(event) => {
        event.preventDefault()
        onSave(text)
      }}
    >
      <label htmlFor={id} className="text-sm font-medium">
        {label}
      </label>
      <Textarea
        id={id}
        value={text}
        onChange={(e) => setText(e.target.value)}
        rows={14}
        className="font-mono text-xs"
      />
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-muted-foreground">
          Markdown.{' '}
          {saved === null
            ? 'Not saved yet: a build only uses saved text.'
            : changed
              ? 'Unsaved changes.'
              : 'Saved.'}
        </p>
        <Button type="submit" size="sm" disabled={pending || (!changed && saved !== null)}>
          {pending ? <Spinner /> : <Save />}
          Save
        </Button>
      </div>
    </form>
  )
}

/** Optional text added to the building agent's prompt, to tailor it to the collection. */
export function GuidanceSection({
  collection,
  context,
  mode,
  onModeChange,
}: {
  collection: string
  context: BuildCollection
  mode: DomainMode
  onModeChange: (mode: DomainMode) => void
}) {
  const checkboxId = useId()
  // The kind chosen last, ticked again when the box is.
  const [kind, setKind] = useState<Exclude<DomainMode, 'none'>>(mode === 'none' ? 'llm' : mode)
  const guidance = useDomainGuidance(collection)
  const update = useUpdateGuidance(collection)
  const blueprint = guidance.data?.blueprint
  const discovery = context.discovery

  return (
    <section aria-label="Domain guidance" className="space-y-3">
      <div className="flex gap-2.5">
        <input
          id={checkboxId}
          type="checkbox"
          checked={mode !== 'none'}
          onChange={(e) => onModeChange(e.target.checked ? kind : 'none')}
          className="mt-0.5 size-4 shrink-0 accent-primary"
        />
        <div className="space-y-0.5">
          <label htmlFor={checkboxId} className="font-medium">
            Tailor the agent to the domain
          </label>
          <p className="text-sm text-muted-foreground">
            Adds a description of the collection&apos;s domain to the agent&apos;s prompt. Off: the agent uses
            its default, domain-neutral prompt.
          </p>
        </div>
      </div>
      {mode === 'none' ? null : (
        <div className="space-y-2 pl-6.5">
          <Tabs
            value={mode}
            onValueChange={(value) => {
              const next = value as Exclude<DomainMode, 'none'>
              setKind(next)
              onModeChange(next)
            }}
          >
            <TabsList aria-label="Domain description">
              {(Object.keys(GUIDANCE_KINDS) as Exclude<DomainMode, 'none'>[]).map((k) => (
                <TabsTrigger key={k} value={k} className="px-3">
                  {GUIDANCE_KINDS[k].label}
                </TabsTrigger>
              ))}
            </TabsList>
          </Tabs>
          <p className="text-sm text-muted-foreground">{GUIDANCE_KINDS[mode].hint}</p>
        </div>
      )}

      {update.error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{errorMessage(update.error)}</AlertDescription>
        </Alert>
      ) : null}
      {guidance.error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{errorMessage(guidance.error)}</AlertDescription>
        </Alert>
      ) : null}

      {mode === 'none' ? null : !guidance.data ? (
        <Skeleton className="ml-6.5 h-40 rounded-lg" />
      ) : mode === 'llm' ? (
        <div className="space-y-3 pl-6.5">
          {blueprint ? (
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="space-y-0.5 text-sm">
                <p>
                  <span className="font-medium">{blueprint.inferred_domain}</span>
                  <span className="text-muted-foreground"> · {blueprint.epistemological_nature}</span>
                </p>
                {blueprint.generated_at ? (
                  <p className="text-xs text-muted-foreground">
                    Discovered {dateFormat.format(new Date(blueprint.generated_at))}
                    {blueprint.source_document_count !== null
                      ? ` from ${blueprint.source_document_count} documents`
                      : ''}
                    {blueprint.edited ? ' · edited by hand' : ''}
                  </p>
                ) : null}
              </div>
              <ConfirmDialog
                trigger={
                  <Button variant="outline" size="sm" disabled={update.isPending || !discovery.ready}>
                    {update.isPending && update.variables?.kind === 'discover' ? <Spinner /> : <RefreshCw />}
                    Discover again
                  </Button>
                }
                title="Discover the domain again?"
                description={<p>The new discovery replaces the current text, your edits included.</p>}
                confirmLabel="Discover again"
                onConfirm={() => update.mutateAsync({ kind: 'discover' })}
              />
            </div>
          ) : (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-dashed p-4">
              <p className="text-sm text-muted-foreground">
                Not discovered yet: discover it now to read and edit the result, or the build discovers it at
                launch, with <span className="font-mono text-xs">{discovery.model}</span>.
              </p>
              <Button
                size="sm"
                disabled={update.isPending || !discovery.ready}
                onClick={() => update.mutate({ kind: 'discover' })}
              >
                {update.isPending ? <Spinner /> : <Sparkles />}
                Discover
              </Button>
            </div>
          )}
          {update.isPending && update.variables?.kind === 'discover' ? (
            <p className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
              <Spinner /> Reading a sample of the documents and describing the domain, with {discovery.model}…
            </p>
          ) : null}
          {!discovery.ready ? (
            <p className="text-sm text-destructive">
              No API key is configured for the discovery model, {discovery.model}: ask an administrator.
            </p>
          ) : null}
          {blueprint &&
          blueprint.source_document_count !== null &&
          blueprint.source_document_count !== context.documents.length ? (
            <p className="flex items-center gap-2 text-sm">
              <TriangleAlert className="size-4 shrink-0 text-amber-600" aria-hidden />
              The collection now has {context.documents.length} documents: this description may be out of
              date.
            </p>
          ) : null}
          {blueprint ? (
            <GuidelinesEditor
              key={`blueprint-${blueprint.generated_at}-${blueprint.text}`}
              label="Discovered guidelines: edit them freely"
              saved={blueprint.text}
              initial={blueprint.text}
              pending={update.isPending}
              onSave={(text) => update.mutate({ kind: 'blueprint', text })}
            />
          ) : null}
        </div>
      ) : (
        <div className="pl-6.5">
          <GuidelinesEditor
            key={`manual-${guidance.data.manual ?? ''}`}
            label="Your guidelines"
            saved={guidance.data.manual}
            initial={guidance.data.manual ?? guidance.data.template}
            pending={update.isPending}
            onSave={(text) => update.mutate({ kind: 'manual', text })}
          />
        </div>
      )}
    </section>
  )
}
