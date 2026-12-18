import { BarChart3, ChevronDown, CircleAlert, CircleCheck, MessagesSquare } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router'

import { errorMessage } from '@/api/client'
import { isActive, useIngestJob, type IngestJob, type JobLogLine } from '@/api/ingest'
import { PageSection } from '@/components/page-section'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Spinner } from '@/components/ui/spinner'
import { formatNumber } from '@/lib/format'
import { cn } from 'cn'

const STATUS_LABEL: Record<IngestJob['status'], string> = {
  pending: 'Waiting',
  running: 'Running',
  done: 'Done',
  failed: 'Failed',
}

const timeFormat = new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium', timeStyle: 'short' })

function Progress({ job }: { job: IngestJob }) {
  const { progress_current: current, progress_total: total } = job
  const known = total > 0
  const share = known ? Math.min(current / total, 1) : 0
  return (
    <div className="space-y-1.5">
      <div
        role="progressbar"
        aria-label="Files processed"
        aria-valuemin={0}
        aria-valuemax={known ? total : undefined}
        aria-valuenow={known ? current : undefined}
        aria-valuetext={
          known ? `${formatNumber(current)} of ${formatNumber(total)} files` : 'Listing the files'
        }
        className="h-2 overflow-hidden rounded-full bg-muted"
      >
        <div
          className={cn(
            'h-full rounded-full transition-[width] duration-500',
            job.status === 'failed' ? 'bg-destructive' : 'bg-primary',
            !known && isActive(job.status) && 'w-1/3 animate-pulse',
          )}
          style={known ? { width: `${share * 100}%` } : undefined}
        />
      </div>
      <p className="text-sm text-muted-foreground">
        {known
          ? `File ${formatNumber(current)} of ${formatNumber(total)}`
          : isActive(job.status)
            ? 'Listing the files…'
            : 'No file processed.'}
      </p>
    </div>
  )
}

/** The job's log, kept scrolled to the latest line unless the reader scrolled up. */
function ProcessingLog({ lines, open }: { lines: JobLogLine[]; open: boolean }) {
  const box = useRef<HTMLPreElement>(null)
  const pinned = useRef(true)
  useEffect(() => {
    if (open && pinned.current && box.current) box.current.scrollTop = box.current.scrollHeight
  }, [lines, open])
  if (!open) return null
  return (
    <pre
      ref={box}
      tabIndex={0}
      aria-label="Processing log"
      onScroll={(event) => {
        const el = event.currentTarget
        pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24
      }}
      className="max-h-80 overflow-auto rounded-lg border bg-background p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap"
    >
      {lines.length > 0 ? lines.map((line) => line.message).join('\n') : 'No log yet.'}
    </pre>
  )
}

/** Follows one ingestion: status, files processed, log, and where to go once it is done. */
export function JobPanel({ jobId }: { jobId: string }) {
  const { data, error, isPending } = useIngestJob(jobId)
  const [logOpen, setLogOpen] = useState<boolean | null>(null)

  if (isPending)
    return (
      <PageSection title="Ingestion">
        <p className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
          <Spinner /> Loading the ingestion…
        </p>
      </PageSection>
    )
  if (error)
    return (
      <PageSection title="Ingestion">
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>{errorMessage(error)}</AlertDescription>
        </Alert>
      </PageSection>
    )

  const { job, lines } = data
  const active = isActive(job.status)
  // Open while the job runs or once it failed, unless the reader chose otherwise.
  const open = logOpen ?? (active || job.status === 'failed')
  const analyse = `/corpus/analyse?collection=${encodeURIComponent(job.collection)}`
  const ask = `/ask?collection=${encodeURIComponent(job.collection)}`

  return (
    <PageSection
      title="Ingestion"
      note={
        <>
          Into <span className="font-medium text-foreground">{job.collection_label}</span>, started{' '}
          {timeFormat.format(new Date(job.created_at))}
        </>
      }
      actions={
        <Badge
          variant={job.status === 'failed' ? 'destructive' : job.status === 'done' ? 'default' : 'secondary'}
          className="gap-1.5"
        >
          {active ? <Spinner className="size-3" /> : null}
          {STATUS_LABEL[job.status]}
        </Badge>
      }
    >
      <div role="status" aria-live="polite" className="sr-only">
        {`Ingestion ${STATUS_LABEL[job.status].toLowerCase()}`}
      </div>
      <Progress job={job} />

      {job.status === 'done' ? (
        <Alert>
          <CircleCheck className="text-primary" />
          <AlertDescription className="flex flex-wrap items-center gap-x-4 gap-y-2">
            <span>The documents are indexed and ready to use.</span>
            <span className="flex gap-2">
              <Button asChild size="sm" variant="outline">
                <Link to={ask}>
                  <MessagesSquare /> Ask
                </Link>
              </Button>
              <Button asChild size="sm" variant="outline">
                <Link to={analyse}>
                  <BarChart3 /> Analyse
                </Link>
              </Button>
            </span>
          </AlertDescription>
        </Alert>
      ) : null}
      {job.status === 'failed' ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>The ingestion failed: the log below says why.</AlertDescription>
        </Alert>
      ) : null}
      {active ? (
        <p className="text-sm text-muted-foreground">
          You can leave this page: the ingestion carries on, and this page picks it up again when you come
          back.
        </p>
      ) : null}

      <div className="space-y-2">
        <Button
          variant="ghost"
          size="sm"
          className="-ml-2"
          aria-expanded={open}
          onClick={() => setLogOpen(!open)}
        >
          <ChevronDown className={cn('transition-transform', open && 'rotate-180')} />
          Processing log
          <span className="font-mono text-xs text-muted-foreground tabular-nums">
            ({formatNumber(lines.length)})
          </span>
        </Button>
        <ProcessingLog lines={lines} open={open} />
      </div>
    </PageSection>
  )
}
