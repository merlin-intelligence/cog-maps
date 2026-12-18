import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef } from 'react'

import { api, unwrap, type Schemas } from './client'
import { collectionKeys } from './collections'

export type BuildCollection = Schemas['BuildCollection']
export type BuildOntology = Schemas['BuildOntology']
export type BuildJob = Schemas['BuildJob']
export type BuildJobKind = BuildJob['kind']
export type OntologyBuildState = Schemas['OntologyBuildState']
export type DomainGuidance = Schemas['DomainGuidance']
export type DomainMode = Schemas['BuildRequest']['domain_mode']
export type ReasoningRequest = Schemas['ReasoningRequest']
export type JobLogLine = Schemas['JobLogLine']
export type SourceOntology = Schemas['SourceOntology']
export type MergeRequest = Schemas['MergeRequest']
export type EditChat = Schemas['EditChat']
export type EditTurn = Schemas['EditTurnView']
export type EditChange = Schemas['EditChange']

const POLL_INTERVAL = 2000
const CHAT_POLL_INTERVAL = 1500

export const buildKeys = {
  all: ['build'] as const,
  collection: (collection: string) => ['build', 'collection', collection] as const,
  guidance: (collection: string) => ['build', 'guidance', collection] as const,
  ontology: (collection: string, ontology: string) => ['build', 'ontology', collection, ontology] as const,
  job: (id: string) => ['build', 'job', id] as const,
  llmCalls: (collection: string, ontology: string) => ['build', 'llm-calls', collection, ontology] as const,
  chat: (collection: string, ontology: string) => ['build', 'chat', collection, ontology] as const,
}

export function isActive(status: BuildJob['status'] | undefined) {
  return status === 'pending' || status === 'running'
}

function collectionPath(collection: string) {
  return { params: { path: { collection } } }
}

function ontologyPath(collection: string, ontologyId: string) {
  return { params: { path: { collection, ontology_id: ontologyId } } }
}

/** The collection's ontologies and documents, and the seeds a build can reuse. */
export function useBuildCollection(collection: string | undefined) {
  return useQuery({
    queryKey: buildKeys.collection(collection ?? ''),
    queryFn: async () =>
      unwrap(await api.GET('/api/build/collections/{collection}', collectionPath(collection!))),
    enabled: Boolean(collection),
  })
}

/** One ontology's latest jobs, the next build's defaults and its backups. */
export function useOntologyBuildState(collection: string, ontologyId: string | undefined) {
  return useQuery({
    queryKey: buildKeys.ontology(collection, ontologyId ?? ''),
    queryFn: async () =>
      unwrap(
        await api.GET(
          '/api/build/collections/{collection}/ontologies/{ontology_id}',
          ontologyPath(collection, ontologyId!),
        ),
      ),
    enabled: Boolean(ontologyId),
  })
}

export function useDomainGuidance(collection: string) {
  return useQuery({
    queryKey: buildKeys.guidance(collection),
    queryFn: async () =>
      unwrap(await api.GET('/api/build/collections/{collection}/guidance', collectionPath(collection))),
  })
}

/** Discovery, or saving guidelines: the guidance comes back as it is now. */
export function useUpdateGuidance(collection: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async (
      change: { kind: 'discover' } | { kind: 'blueprint' | 'manual'; text: string },
    ): Promise<DomainGuidance> => {
      if (change.kind === 'discover')
        return unwrap(
          await api.POST('/api/build/collections/{collection}/guidance/discover', collectionPath(collection)),
        )
      const body = { text: change.text }
      return change.kind === 'blueprint'
        ? unwrap(
            await api.PUT('/api/build/collections/{collection}/guidance/blueprint', {
              ...collectionPath(collection),
              body,
            }),
          )
        : unwrap(
            await api.PUT('/api/build/collections/{collection}/guidance/manual', {
              ...collectionPath(collection),
              body,
            }),
          )
    },
    onSuccess: (guidance) => queryClient.setQueryData(buildKeys.guidance(collection), guidance),
    onSettled: () => void queryClient.invalidateQueries({ queryKey: ['build', 'llm-calls', collection] }),
  })
}

/** After a launch: the ontology lists and states show the new job. */
function useJobStarted(collection: string) {
  const queryClient = useQueryClient()
  return (job: BuildJob) => {
    queryClient.setQueryData(buildKeys.job(job.id), { job, lines: [] })
    void queryClient.invalidateQueries({ queryKey: buildKeys.collection(collection) })
    void queryClient.invalidateQueries({ queryKey: ['build', 'ontology', collection] })
  }
}

export function useStartBuild(collection: string) {
  const started = useJobStarted(collection)
  return useMutation({
    mutationFn: async (body: Schemas['BuildRequest']) =>
      unwrap(
        await api.POST('/api/build/collections/{collection}/builds', { ...collectionPath(collection), body }),
      ),
    onSuccess: started,
  })
}

export function useStartReasoning(collection: string, ontologyId: string) {
  const started = useJobStarted(collection)
  return useMutation({
    mutationFn: async (body: ReasoningRequest) =>
      unwrap(
        await api.POST('/api/build/collections/{collection}/ontologies/{ontology_id}/reasoning', {
          ...ontologyPath(collection, ontologyId),
          body,
        }),
      ),
    onSuccess: started,
  })
}

export type FollowedJob = { job: BuildJob; lines: JobLogLine[] }

/** A job, polled every 2 s while it runs, with its whole log so far. */
export function useBuildJob(jobId: string | undefined) {
  const queryClient = useQueryClient()
  const query = useQuery({
    queryKey: buildKeys.job(jobId ?? ''),
    queryFn: async (): Promise<FollowedJob> => {
      // The log so far is the query's own data: only the new lines are asked for.
      const lines = queryClient.getQueryData<FollowedJob>(buildKeys.job(jobId!))?.lines ?? []
      const after = lines.at(-1)?.id ?? 0
      const body = unwrap(
        await api.GET('/api/build/jobs/{job_id}', { params: { path: { job_id: jobId! }, query: { after } } }),
      )
      const fresh = body.logs.filter((line) => line.id > after)
      return { job: body.job, lines: fresh.length > 0 ? [...lines, ...fresh] : lines }
    },
    enabled: Boolean(jobId),
    refetchInterval: (q) => (isActive(q.state.data?.job.status) ? POLL_INTERVAL : false),
  })

  // Once the job ends, the ontology (its graph, its listing, its backups) may have changed.
  const status = query.data?.job.status
  const watched = useRef(false)
  useEffect(() => {
    if (isActive(status)) watched.current = true
    else if (status && watched.current) {
      watched.current = false
      void queryClient.invalidateQueries({ queryKey: buildKeys.all })
      void queryClient.invalidateQueries({ queryKey: collectionKeys.all })
    }
  }, [status, queryClient])
  return query
}

export function useBuildLlmCalls(collection: string, ontologyId: string, { poll }: { poll: boolean }) {
  return useQuery({
    queryKey: buildKeys.llmCalls(collection, ontologyId),
    queryFn: async () =>
      unwrap(
        await api.GET(
          '/api/build/collections/{collection}/ontologies/{ontology_id}/llm-calls',
          ontologyPath(collection, ontologyId),
        ),
      ),
    refetchInterval: poll ? 5000 : false,
    enabled: Boolean(ontologyId),
  })
}

export function backupUrl(collection: string, ontologyId: string, backupId: string) {
  return `/api/build/collections/${encodeURIComponent(collection)}/ontologies/${encodeURIComponent(ontologyId)}/backups/${backupId}`
}

export function useRestoreBackup(collection: string, ontologyId: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async (backupId: string) =>
      unwrap(
        await api.POST(
          '/api/build/collections/{collection}/ontologies/{ontology_id}/backups/{backup_id}/restore',
          { params: { path: { collection, ontology_id: ontologyId, backup_id: backupId } } },
        ),
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: buildKeys.ontology(collection, ontologyId) })
    },
  })
}

/** Merge two ontologies, of any collections the user can see, into a new one. */
export function useStartMerge(collection: string) {
  const started = useJobStarted(collection)
  return useMutation({
    mutationFn: async (body: MergeRequest) =>
      unwrap(
        await api.POST('/api/build/collections/{collection}/merges', { ...collectionPath(collection), body }),
      ),
    onSuccess: started,
  })
}

/** Copy an ontology the user can see into a new one, to edit it by chat. */
export function useStartCopy(collection: string) {
  const started = useJobStarted(collection)
  return useMutation({
    mutationFn: async (body: Schemas['CopyRequest']) =>
      unwrap(
        await api.POST('/api/build/collections/{collection}/copies', { ...collectionPath(collection), body }),
      ),
    onSuccess: started,
  })
}

/** The correspondences a merge found between its two sources, in SSSOM. */
export function alignmentUrl(collection: string, ontologyId: string) {
  return `/api/build/collections/${encodeURIComponent(collection)}/ontologies/${encodeURIComponent(ontologyId)}/alignment`
}

/**
 * The conversation with the editing agent about a copy, polled while the agent works
 * (answering, applying or undoing). Once applying or undoing ends, the ontology changed.
 */
export function useEditChat(collection: string, ontologyId: string) {
  const queryClient = useQueryClient()
  const query = useQuery({
    queryKey: buildKeys.chat(collection, ontologyId),
    queryFn: async () =>
      unwrap(
        await api.GET(
          '/api/build/collections/{collection}/ontologies/{ontology_id}/chat',
          ontologyPath(collection, ontologyId),
        ),
      ),
    refetchInterval: (q) => (q.state.data?.running ? CHAT_POLL_INTERVAL : false),
  })

  const running = query.data?.running ?? null
  const previous = useRef<EditChat['running']>(null)
  useEffect(() => {
    const ended = previous.current
    previous.current = running
    if (!ended || running) return
    void queryClient.invalidateQueries({ queryKey: buildKeys.llmCalls(collection, ontologyId) })
    if (ended !== 'ask') {
      void queryClient.invalidateQueries({ queryKey: buildKeys.ontology(collection, ontologyId) })
      void queryClient.invalidateQueries({ queryKey: collectionKeys.all })
    }
  }, [running, collection, ontologyId, queryClient])
  return query
}

type ChatAction =
  | { kind: 'ask'; request: string }
  | { kind: 'apply'; changes: number[] }
  | { kind: 'undo' }
  | { kind: 'discard' }

/** Ask the agent, apply or drop its proposals, undo the last applied ones. */
export function useChatAction(collection: string, ontologyId: string) {
  const queryClient = useQueryClient()
  const path = ontologyPath(collection, ontologyId)
  return useMutation({
    mutationFn: async (action: ChatAction) => {
      const base = '/api/build/collections/{collection}/ontologies/{ontology_id}/chat' as const
      switch (action.kind) {
        case 'ask':
          return unwrap(await api.POST(base, { ...path, body: { request: action.request } }))
        case 'apply':
          return unwrap(await api.POST(`${base}/apply`, { ...path, body: { changes: action.changes } }))
        case 'undo':
          return unwrap(await api.POST(`${base}/undo`, path))
        case 'discard':
          return unwrap(await api.POST(`${base}/discard`, path))
      }
    },
    onSuccess: (chat) => queryClient.setQueryData(buildKeys.chat(collection, ontologyId), chat),
  })
}

/** Start the conversation over: the ontology is left as it is. */
export function useResetChat(collection: string, ontologyId: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async () =>
      unwrap(
        await api.DELETE(
          '/api/build/collections/{collection}/ontologies/{ontology_id}/chat',
          ontologyPath(collection, ontologyId),
        ),
      ),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: buildKeys.chat(collection, ontologyId) }),
  })
}
