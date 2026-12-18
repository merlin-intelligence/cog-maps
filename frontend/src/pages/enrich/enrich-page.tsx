import { CircleAlert, History, Play, ScanText } from 'lucide-react'
import { useState } from 'react'
import { useSearchParams } from 'react-router'

import { errorMessage } from '@/api/client'
import { useCollections, type CollectionSummary } from '@/api/collections'
import {
  isActive,
  useCollectionIngestState,
  useIngestJob,
  useIngestOptions,
  useResumeIngestion,
  useUploadFiles,
  type IngestJob,
  type IngestOptions,
  type IngestTarget,
} from '@/api/ingest'
import { PageHeader } from '@/components/page-header'
import { PageSection } from '@/components/page-section'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { Spinner } from '@/components/ui/spinner'

import { DestinationPicker } from './destination'
import { COLLECTION_NAME, existingByName, uploadProblem, type Destination } from './model'
import { JobPanel } from './job-panel'
import { UploadPanel } from './upload-panel'

const DESCRIPTION =
  'Add documents to a collection: they are read, split into passages and embedded, ready to ask and analyse.'
const MB = 1024 * 1024

function initialDestination(collections: CollectionSummary[], requested: string | null): Destination {
  const own =
    collections.find((c) => c.id === requested) ?? collections.find((c) => !c.is_public) ?? collections[0]
  return own ? { mode: 'existing', collection: own.id } : { mode: 'new', name: '', public: false }
}

/** The collection id `destination` points to, when it is one the caller already has. */
function destinationCollection(destination: Destination, collections: CollectionSummary[]) {
  if (destination.mode === 'existing') return destination.collection
  return existingByName(collections, destination.name, destination.public)?.id
}

function toTarget(destination: Destination): IngestTarget | null {
  if (destination.mode === 'existing')
    return destination.collection ? { collection: destination.collection } : null
  return COLLECTION_NAME.test(destination.name)
    ? { name: destination.name, public: destination.public }
    : null
}

function OcrNote({ available }: { available: boolean }) {
  return (
    <p className="flex items-center gap-2 text-sm text-muted-foreground">
      <ScanText className="size-4" aria-hidden />
      {available
        ? 'OCR is on: text in scanned PDFs is read too.'
        : 'OCR is off on this server: scanned PDFs yield no text.'}
    </p>
  )
}

type SourcesProps = {
  options: IngestOptions
  target: IngestTarget | null
  collection: string | undefined
  /** A job already running into the destination: nothing else can start meanwhile. */
  busyWith: IngestJob | undefined
  onStarted: (job: IngestJob) => void
}

function Sources({ options, target, collection, busyWith, onStarted }: SourcesProps) {
  const [files, setFiles] = useState<File[]>([])
  const upload = useUploadFiles()
  const resume = useResumeIngestion()
  const state = useCollectionIngestState(collection)
  const maxBytes = options.max_upload_mb * MB
  const starting = upload.isPending || resume.isPending
  const error = upload.error ?? resume.error

  const problem = !target
    ? 'Choose a collection, or a valid name for a new one.'
    : busyWith
      ? 'An ingestion is already running in this collection: wait for it to finish.'
      : uploadProblem(files, options.upload_extensions, maxBytes)

  const reset = () => {
    upload.reset()
    resume.reset()
  }
  const start = () => {
    if (!target || problem) return
    reset()
    upload.mutate(
      { target, files },
      {
        onSuccess: (job) => {
          setFiles([])
          onStarted(job)
        },
      },
    )
  }

  return (
    <PageSection title="Documents" note="Files already in the collection are skipped.">
      <UploadPanel
        files={files}
        onChange={setFiles}
        extensions={options.upload_extensions}
        maxBytes={maxBytes}
        disabled={starting}
      />

      <OcrNote available={options.ocr_available} />

      {error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{errorMessage(error)}</AlertDescription>
        </Alert>
      ) : null}

      <div className="flex flex-wrap items-center gap-3 border-t pt-4">
        <Button onClick={start} disabled={Boolean(problem) || starting}>
          {starting ? <Spinner /> : <Play />}
          Start ingestion
        </Button>
        {upload.progress !== null ? (
          <span className="text-sm text-muted-foreground" role="status">
            Uploading… {Math.round(upload.progress * 100)}%
          </span>
        ) : problem && !starting ? (
          <span className="text-sm text-muted-foreground">{problem}</span>
        ) : null}
      </div>

      {collection && state.data?.resumable && !busyWith ? (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border bg-background p-3">
          <p className="text-sm text-muted-foreground">
            <span className="font-medium text-foreground">Resume earlier ingestions.</span> Goes through what
            you ingested into this collection before, skipping what is already there: useful after an
            interruption.
          </p>
          <Button
            variant="outline"
            size="sm"
            disabled={starting}
            onClick={() => {
              reset()
              resume.mutate(collection, { onSuccess: onStarted })
            }}
          >
            <History />
            Resume
          </Button>
        </div>
      ) : null}
    </PageSection>
  )
}

function EnrichForm({ collections, options }: { collections: CollectionSummary[]; options: IngestOptions }) {
  const [params, setParams] = useSearchParams()
  const writable = collections.filter((c) => c.can_modify)
  const [destination, setDestination] = useState<Destination>(() =>
    initialDestination(writable, params.get('collection')),
  )
  const collection = destinationCollection(destination, writable)
  const state = useCollectionIngestState(collection)

  // The job to show: the one started here (in the URL, so a reload keeps it), or one
  // already running into the destination (started elsewhere, or before leaving the page).
  const latest = state.data?.latest_job ?? undefined
  const jobId = params.get('job') ?? (latest && isActive(latest.status) ? latest.id : undefined)
  const followed = useIngestJob(jobId).data?.job
  const busyWith =
    latest && isActive(latest.status)
      ? latest
      : followed && isActive(followed.status) && followed.collection === collection
        ? followed
        : undefined

  const choose = (next: Destination) => {
    setDestination(next)
    setParams(
      (current) => {
        const updated = new URLSearchParams(current)
        if (next.mode === 'existing' && next.collection) updated.set('collection', next.collection)
        else updated.delete('collection')
        return updated
      },
      { replace: true },
    )
  }
  const started = (job: IngestJob) =>
    setParams((current) => {
      const updated = new URLSearchParams(current)
      updated.set('job', job.id)
      return updated
    })

  return (
    <div className="space-y-6">
      <PageSection title="Destination">
        <DestinationPicker
          collections={writable}
          value={destination}
          onChange={choose}
          canCreatePublic={options.can_create_public}
        />
      </PageSection>
      <Sources
        options={options}
        target={toTarget(destination)}
        collection={collection}
        busyWith={busyWith}
        onStarted={started}
      />
      {jobId ? <JobPanel jobId={jobId} /> : null}
    </div>
  )
}

export function EnrichPage() {
  const collections = useCollections()
  const options = useIngestOptions()
  const error = collections.error ?? options.error

  return (
    <div className="space-y-8">
      <PageHeader title="Enrich corpus" description={DESCRIPTION} />
      {error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{errorMessage(error)}</AlertDescription>
        </Alert>
      ) : collections.data && options.data ? (
        <EnrichForm collections={collections.data} options={options.data} />
      ) : (
        <div className="space-y-6" role="status" aria-label="Loading">
          <Skeleton className="h-36 rounded-xl" />
          <Skeleton className="h-72 rounded-xl" />
        </div>
      )}
    </div>
  )
}
