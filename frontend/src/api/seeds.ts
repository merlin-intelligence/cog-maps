import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef } from 'react'

import { api, postFormWithProgress, unwrap, type Schemas } from './client'
import { collectionKeys } from './collections'

export type SeedTask = Schemas['SeedTask']
export type SeedFormat = NonNullable<Schemas['SeedUrlRequest']['format']>

export const SEED_FORMATS: SeedFormat[] = ['ttl', 'xml', 'nt', 'n3', 'jsonld']
export const SEED_ID = /^[A-Za-z0-9_.-]{1,64}$/

const POLL_INTERVAL = 2_000

export const seedTaskKeys = {
  running: ['seed-tasks', 'running'] as const,
  task: (id: string) => ['seed-tasks', id] as const,
}

/** The seed load or reindex running now (to follow it after a reload). */
export function useRunningSeedTask() {
  return useQuery({
    queryKey: seedTaskKeys.running,
    queryFn: async () => unwrap(await api.GET('/api/seed-tasks')) ?? null,
  })
}

/** A seed task, polled every 2 s while it runs; the seed list is refreshed once it ends. */
export function useSeedTask(id: string | undefined) {
  const query = useQuery({
    queryKey: seedTaskKeys.task(id ?? ''),
    queryFn: async () =>
      unwrap(await api.GET('/api/seed-tasks/{task_id}', { params: { path: { task_id: id! } } })),
    enabled: Boolean(id),
    refetchInterval: (q) => (q.state.data?.status === 'running' ? POLL_INTERVAL : false),
  })
  const queryClient = useQueryClient()
  const status = query.data?.status
  const settled = useRef<string | null>(null)
  useEffect(() => {
    if (!id || !status || status === 'running' || settled.current === id) return
    settled.current = id
    void queryClient.invalidateQueries({ queryKey: collectionKeys.seeds })
    void queryClient.invalidateQueries({ queryKey: seedTaskKeys.running })
  }, [id, status, queryClient])
  return query
}

type SeedOptions = { seedId?: string; format?: SeedFormat }

export function useLoadSeed() {
  return useMutation({
    mutationFn: async (source: ({ file: File } | { url: string }) & SeedOptions): Promise<SeedTask> => {
      if ('url' in source)
        return unwrap(
          await api.POST('/api/seeds/url', {
            body: { url: source.url, seed_id: source.seedId || null, format: source.format ?? null },
          }),
        )
      const form = new FormData()
      form.append('file', source.file, source.file.name)
      if (source.seedId) form.append('seed_id', source.seedId)
      if (source.format) form.append('format', source.format)
      return postFormWithProgress<SeedTask>('/api/seeds/file', form)
    },
  })
}

export function useReindexSeed() {
  return useMutation({
    mutationFn: async (seedId: string) =>
      unwrap(await api.POST('/api/seeds/{seed_id}/reindex', { params: { path: { seed_id: seedId } } })),
  })
}
