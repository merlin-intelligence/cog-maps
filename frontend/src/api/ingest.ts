import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'

import { api, postFormWithProgress, unwrap, type Schemas } from './client'
import { collectionKeys } from './collections'

export type IngestOptions = Schemas['IngestOptions']
export type IngestJob = Schemas['IngestJob']
export type JobLogLine = Schemas['JobLogLine']
export type JobStatus = IngestJob['status']

/** Where documents go: an existing collection (its id), or a new one. */
export type IngestTarget = { collection: string } | { name: string; public: boolean }

export const ingestKeys = {
  options: ['ingest', 'options'] as const,
  collection: (id: string) => ['ingest', 'collection', id] as const,
  job: (id: string) => ['ingest', 'job', id] as const,
}

const POLL_INTERVAL = 2_000

type FollowedJob = { job: IngestJob; lines: JobLogLine[] }

export function isActive(status: JobStatus | undefined) {
  return status === 'pending' || status === 'running'
}

export function useIngestOptions() {
  return useQuery({
    queryKey: ingestKeys.options,
    queryFn: async () => unwrap(await api.GET('/api/ingest/options')),
    staleTime: 5 * 60_000,
  })
}

/** The collection's latest ingestion and whether the caller can resume theirs. */
export function useCollectionIngestState(collection: string | undefined) {
  return useQuery({
    queryKey: ingestKeys.collection(collection ?? ''),
    queryFn: async () =>
      unwrap(
        await api.GET('/api/ingest/collections/{collection}', {
          params: { path: { collection: collection! } },
        }),
      ),
    enabled: Boolean(collection),
  })
}

/**
 * Follows a job: its status every 2 s while it is pending or running, and its whole log,
 * fetched a few lines at a time (each poll asks only for the lines after the last one).
 */
export function useIngestJob(jobId: string | undefined) {
  const queryClient = useQueryClient()
  const query = useQuery({
    queryKey: ingestKeys.job(jobId ?? ''),
    queryFn: async (): Promise<FollowedJob> => {
      // The log so far is the query's own data: every component following the job shares it.
      const lines = queryClient.getQueryData<FollowedJob>(ingestKeys.job(jobId!))?.lines ?? []
      const after = lines.at(-1)?.id ?? 0
      const body = unwrap(
        await api.GET('/api/ingest/jobs/{job_id}', {
          params: { path: { job_id: jobId! }, query: { after } },
        }),
      )
      const fresh = body.logs.filter((line) => line.id > after)
      return { job: body.job, lines: fresh.length > 0 ? [...lines, ...fresh] : lines }
    },
    enabled: Boolean(jobId),
    refetchInterval: (q) => (isActive(q.state.data?.job.status) ? POLL_INTERVAL : false),
  })

  // Once the job ends, every read of its collection (lists, counts, analysis) may have changed.
  const status = query.data?.job.status
  const settled = useRef<string | null>(null)
  useEffect(() => {
    if (!jobId || !status || isActive(status) || settled.current === jobId) return
    settled.current = jobId
    void queryClient.invalidateQueries({ queryKey: collectionKeys.all })
    void queryClient.invalidateQueries({ queryKey: ['ingest', 'collection'] })
  }, [jobId, status, queryClient])

  return query
}

function targetFields(target: IngestTarget): Record<string, string> {
  return 'collection' in target
    ? { collection: target.collection }
    : { name: target.name, public: String(target.public) }
}

export function useUploadFiles() {
  const [progress, setProgress] = useState<number | null>(null)
  const mutation = useMutation({
    mutationFn: async ({ target, files }: { target: IngestTarget; files: File[] }) => {
      const form = new FormData()
      for (const [key, value] of Object.entries(targetFields(target))) form.append(key, value)
      for (const file of files) form.append('files', file, file.name)
      setProgress(0)
      try {
        return await postFormWithProgress<IngestJob>('/api/ingest/uploads', form, {
          onProgress: (sent, total) => setProgress(total > 0 ? sent / total : 0),
        })
      } finally {
        setProgress(null)
      }
    },
  })
  return { ...mutation, progress }
}

export function useResumeIngestion() {
  return useMutation({
    mutationFn: async (collection: string) =>
      unwrap(await api.POST('/api/ingest/resume', { body: { collection } })),
  })
}
