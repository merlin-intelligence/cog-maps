import { ChevronDown, CircleAlert, CircleCheck, Download, TriangleAlert } from 'lucide-react'
import { useState, type ReactNode } from 'react'

import { isActive, useBuildJob, type BuildJob } from '@/api/building'
import { errorMessage } from '@/api/client'
import { JobLog } from '@/components/job-log'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Spinner } from '@/components/ui/spinner'
import { formatNumber } from '@/lib/format'
import { cn } from 'cn'

import { ExploreButton } from './explore-button'
import { JOB_TITLES } from './model'

const STATUS_LABEL: Record<BuildJob['status'], string> = {
  pending: 'Waiting',
  running: 'Running',
  done: 'Done',
  failed: 'Failed',
}

const timeFormat = new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium', timeStyle: 'short' })

function Progress({ job }: { job: BuildJob }) {
  const { progress_current: current, progress_total: total } = job
  const known = total > 0
  const unit = job.kind === 'build' ? 'Iteration' : 'Step'
  return (
    <div className="space-y-1.5">
      <div
        role="progressbar"
        aria-label={`${JOB_TITLES[job.kind]} progress`}
        aria-valuemin={0}
        aria-valuemax={known ? total : undefined}
        aria-valuenow={known ? current : undefined}
        className="h-2 overflow-hidden rounded-full bg-muted"
      >
        <div
          className={cn(
            'h-full rounded-full bg-primary transition-[width] duration-500',
            !known && 'w-1/3 animate-pulse',
          )}
          style={known ? { width: `${Math.min(current / total, 1) * 100}%` } : undefined}
        />
      </div>
      <p className="text-sm text-muted-foreground">
        {known ? `${unit} ${formatNumber(current)} of ${formatNumber(total)}` : 'Starting…'}
      </p>
    </div>
  )
}

function downloadLog(job: BuildJob, lines: { message: string }[]) {
  const blob = new Blob([lines.map((l) => l.message).join('\n') + '\n'], { type: 'text/plain' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = `${job.kind}-${job.created_at.slice(0, 19).replace(/:/g, '')}.log`
  link.click()
  URL.revokeObjectURL(url)
}

type JobSectionProps = {
  jobId: string
  /** What the job did, once done. */
  result?: (job: BuildJob) => ReactNode
  /** Said under a failure, after "the log says why". */
  failureHint?: string
  /** The job's collection: once done, a link to look at its ontology in Explore ontology. */
  collection?: string
}

/** Follows one job: status, progress, log (downloadable), and its result once done. */
export function JobSection({ jobId, result, failureHint, collection }: JobSectionProps) {
  const { data, error } = useBuildJob(jobId)
  const [logOpen, setLogOpen] = useState<boolean | null>(null)

  if (error)
    return (
      <Alert variant="destructive">
        <CircleAlert />
        <AlertDescription>{errorMessage(error)}</AlertDescription>
      </Alert>
    )
  if (!data)
    return (
      <p className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
        <Spinner /> Loading the job…
      </p>
    )

  const { job, lines } = data
  const active = isActive(job.status)
  const open = logOpen ?? (active || job.status === 'failed')
  const title = JOB_TITLES[job.kind]

  return (
    <section aria-label={`${title} job`} className="space-y-4 rounded-lg border bg-background p-4">
      <header className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm">
          <span className="font-medium">{title}</span>
          <span className="text-muted-foreground">
            {' '}
            · started {timeFormat.format(new Date(job.created_at))}
            {job.model ? ` · ${job.model}` : ''}
          </span>
        </p>
        <Badge
          variant={job.status === 'failed' ? 'destructive' : job.status === 'done' ? 'default' : 'secondary'}
          className="gap-1.5"
        >
          {active ? <Spinner className="size-3" /> : null}
          {STATUS_LABEL[job.status]}
        </Badge>
      </header>
      <div role="status" aria-live="polite" className="sr-only">
        {`${title} ${STATUS_LABEL[job.status].toLowerCase()}`}
      </div>

      {active ? (
        <>
          <Progress job={job} />
          <p className="text-sm text-muted-foreground">
            You can leave this page: the job carries on, and shows up here when you come back.
          </p>
        </>
      ) : null}
      {job.status === 'failed' ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription>
            The {title.toLowerCase()} failed: the log says why.{failureHint ? ` ${failureHint}` : ''}
          </AlertDescription>
        </Alert>
      ) : null}
      {job.status === 'done' ? (
        <>
          <Alert>
            <CircleCheck className="text-primary" />
            <AlertDescription>{title} complete.</AlertDescription>
          </Alert>
          {result?.(job)}
          {collection ? <ExploreButton collection={collection} ontologyId={job.ontology_id} /> : null}
        </>
      ) : null}

      <div className="space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <Button
            variant="ghost"
            size="sm"
            className="-ml-2"
            aria-expanded={open}
            onClick={() => setLogOpen(!open)}
          >
            <ChevronDown className={cn('transition-transform', open && 'rotate-180')} />
            Log
            <span className="font-mono text-xs text-muted-foreground tabular-nums">
              ({formatNumber(lines.length)})
            </span>
          </Button>
          {lines.length ? (
            <Button variant="ghost" size="sm" onClick={() => downloadLog(job, lines)}>
              <Download />
              Download the log
            </Button>
          ) : null}
        </div>
        <JobLog lines={lines} open={open} label={`${title} log`} />
      </div>
    </section>
  )
}

/** How many chunks a build left to process: whether to launch it again. */
export function BuildResult({ job }: { job: BuildJob }) {
  const result = job.result as { pending_chunks?: number | null } | null
  const pending = result && !Array.isArray(result) ? result.pending_chunks : undefined
  if (pending === undefined || pending === null) return null
  return pending ? (
    <p className="flex items-center gap-2 text-sm">
      <TriangleAlert className="size-4 shrink-0 text-amber-600" aria-hidden />
      {formatNumber(pending)} {pending === 1 ? 'chunk is' : 'chunks are'} still to process: launch the build
      again to process them (processed chunks are skipped).
    </p>
  ) : (
    <p className="text-sm text-muted-foreground">Every chunk has been processed.</p>
  )
}
