import { CircleAlert, CircleCheck, Upload } from 'lucide-react'
import { useId, useState } from 'react'

import { errorMessage } from '@/api/client'
import { SEED_FORMATS, SEED_ID, useLoadSeed, useSeedTask, type SeedFormat, type SeedTask } from '@/api/seeds'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Spinner } from '@/components/ui/spinner'
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs'

const RDF_ACCEPT = '.ttl,.turtle,.owl,.rdf,.xml,.nt,.n3,.jsonld,.json'
const FORMAT_LABELS: Record<SeedFormat, string> = {
  ttl: 'Turtle',
  xml: 'RDF/XML',
  nt: 'N-Triples',
  n3: 'N3',
  jsonld: 'JSON-LD',
}

/** The dialog to load (or replace) a seed from a file or a URL; the load runs in the background. */
export function SeedLoader({
  seedIds,
  disabled,
  onStarted,
}: {
  seedIds: string[]
  disabled?: boolean
  onStarted: (task: SeedTask) => void
}) {
  const [open, setOpen] = useState(false)
  const [source, setSource] = useState<'file' | 'url'>('file')
  const [file, setFile] = useState<File | null>(null)
  const [url, setUrl] = useState('')
  const [seedId, setSeedId] = useState('')
  const [format, setFormat] = useState<SeedFormat | 'auto'>('auto')
  const load = useLoadSeed()
  const ids = { file: useId(), url: useId(), seed: useId(), seedHint: useId(), format: useId() }

  const idInvalid = seedId !== '' && !SEED_ID.test(seedId)
  const replaces = seedIds.includes(seedId)
  const ready =
    !idInvalid && (source === 'file' ? file !== null : /^https?:\/\/\S+$/.test(url.trim())) && !load.isPending

  const submit = () => {
    if (!ready) return
    const options = { seedId: seedId || undefined, format: format === 'auto' ? undefined : format }
    load.mutate(source === 'file' ? { file: file!, ...options } : { url: url.trim(), ...options }, {
      onSuccess: (task) => {
        setOpen(false)
        setFile(null)
        setUrl('')
        setSeedId('')
        setFormat('auto')
        onStarted(task)
      },
    })
  }

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        setOpen(next)
        if (!next) load.reset()
      }}
    >
      <DialogTrigger asChild>
        <Button size="sm" disabled={disabled}>
          <Upload />
          Load a seed
        </Button>
      </DialogTrigger>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>Load a seed ontology</DialogTitle>
          <DialogDescription>
            A reference ontology (FIBO, schema.org, a domain standard…) that builds can reuse terms from.
            Loading and indexing a large one takes minutes: it carries on in the background.
          </DialogDescription>
        </DialogHeader>

        <form
          className="space-y-4"
          onSubmit={(event) => {
            event.preventDefault()
            submit()
          }}
        >
          <Tabs value={source} onValueChange={(value) => setSource(value as 'file' | 'url')}>
            <TabsList aria-label="Source">
              <TabsTrigger value="file">File</TabsTrigger>
              <TabsTrigger value="url">URL</TabsTrigger>
            </TabsList>
          </Tabs>

          {source === 'file' ? (
            <div className="space-y-1.5">
              <Label htmlFor={ids.file}>RDF file</Label>
              <Input
                id={ids.file}
                type="file"
                accept={RDF_ACCEPT}
                onChange={(event) => setFile(event.target.files?.[0] ?? null)}
              />
              <p className="text-sm text-muted-foreground">Turtle, RDF/XML, OWL, N-Triples, N3 or JSON-LD.</p>
            </div>
          ) : (
            <div className="space-y-1.5">
              <Label htmlFor={ids.url}>URL</Label>
              <Input
                id={ids.url}
                type="url"
                value={url}
                onChange={(event) => setUrl(event.target.value)}
                placeholder="https://spec.edmcouncil.org/fibo/ontology/…"
                spellCheck={false}
              />
            </div>
          )}

          <div className="grid gap-4 sm:grid-cols-2">
            <div className="space-y-1.5">
              <Label htmlFor={ids.seed}>Seed id (optional)</Label>
              <Input
                id={ids.seed}
                value={seedId}
                onChange={(event) => setSeedId(event.target.value.trim())}
                maxLength={64}
                spellCheck={false}
                autoComplete="off"
                aria-invalid={idInvalid}
                aria-describedby={ids.seedHint}
              />
              <p
                id={ids.seedHint}
                className={idInvalid ? 'text-sm text-destructive' : 'text-sm text-muted-foreground'}
              >
                {idInvalid
                  ? "Letters, digits, '_', '-' and '.' only."
                  : replaces
                    ? 'Already loaded: loading replaces it.'
                    : 'Default: from the file name or URL.'}
              </p>
            </div>
            <div className="space-y-1.5">
              <Label htmlFor={ids.format}>Format</Label>
              <Select value={format} onValueChange={(value) => setFormat(value as SeedFormat | 'auto')}>
                <SelectTrigger id={ids.format} className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent position="popper">
                  <SelectItem value="auto">Detect automatically</SelectItem>
                  {SEED_FORMATS.map((f) => (
                    <SelectItem key={f} value={f}>
                      {FORMAT_LABELS[f]}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>

          {load.error ? (
            <Alert variant="destructive">
              <CircleAlert />
              <AlertDescription>{errorMessage(load.error)}</AlertDescription>
            </Alert>
          ) : null}

          <DialogFooter>
            <Button type="submit" disabled={!ready}>
              {load.isPending ? <Spinner /> : <Upload />}
              Load seed
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

/** Where a seed load or reindex stands, polled while it runs. */
export function SeedTaskStatus({ taskId, onDismiss }: { taskId: string; onDismiss: () => void }) {
  const { data: task, error } = useSeedTask(taskId)
  if (error)
    return (
      <Alert variant="destructive">
        <CircleAlert />
        <AlertDescription>{errorMessage(error)}</AlertDescription>
      </Alert>
    )
  if (!task) return null
  const what =
    task.kind === 'reindex'
      ? `Reindexing ${task.seed_id}`
      : `Loading ${task.seed_id ?? task.source.split('/').pop() ?? task.source}`

  if (task.status === 'running')
    return (
      <Alert>
        <Spinner />
        <AlertDescription role="status">
          {what}… A large ontology takes minutes: you can leave the page, it carries on.
        </AlertDescription>
      </Alert>
    )
  return (
    <Alert variant={task.status === 'failed' ? 'destructive' : 'default'}>
      {task.status === 'failed' ? <CircleAlert /> : <CircleCheck className="text-primary" />}
      <AlertDescription className="space-y-2">
        <p role="status">
          {task.status === 'failed' ? `${what} failed.` : `${what}: done.`}{' '}
          <button type="button" className="underline underline-offset-2" onClick={onDismiss}>
            Dismiss
          </button>
        </p>
        {task.message ? (
          <pre className="max-h-48 overflow-auto rounded border bg-background p-2 font-mono text-xs whitespace-pre-wrap text-foreground">
            {task.message}
          </pre>
        ) : null}
      </AlertDescription>
    </Alert>
  )
}
