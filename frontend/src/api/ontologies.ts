import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback } from 'react'

import { askKeys, readEvents } from './ask'
import { api, ApiError, unwrap, type Schemas } from './client'
import { useSettings } from './queries'

export type OntologySummary = Schemas['OntologySummary']
export type SparqlResult = Schemas['SparqlResult']
export type OntologyTurn = Schemas['OntologyTurn']
export type OntologyGraphData = Schemas['OntologyGraphData']
export type TurnChunk = Schemas['TurnChunk']
type SearchEvent = Schemas['SearchLog'] | Schemas['SearchDone'] | Schemas['SearchFailed']
type OntologyRef = Pick<OntologySummary, 'collection' | 'id'>

/** The page whose language model requests the impact footer lists. */
export const SEARCH_PAGE = 'ontology_explorer'

export const ontologyKeys = {
  // Under the collections key: deleting a collection or an ontology refreshes the list.
  list: ['collections', 'ontologies'] as const,
  model: ['ontology-search', 'model'] as const,
  conversation: (ontology: OntologyRef) => ['ontology-search', ontology.collection, ontology.id] as const,
}

/** The built ontologies of the collections the caller sees. */
export function useOntologies() {
  return useQuery({
    queryKey: ontologyKeys.list,
    queryFn: async () => unwrap(await api.GET('/api/ontologies')),
  })
}

function ontologyPath(ontology: Pick<OntologySummary, 'collection' | 'id'>) {
  return `/api/ontologies/${encodeURIComponent(ontology.collection)}/${encodeURIComponent(ontology.id)}`
}

/** The standalone explorer page, for a sandboxed iframe. */
export function explorerUrl(ontology: Pick<OntologySummary, 'collection' | 'id'>) {
  return `${ontologyPath(ontology)}/explorer`
}

export function turtleUrl(ontology: Pick<OntologySummary, 'collection' | 'id'>) {
  return `${ontologyPath(ontology)}/turtle`
}

export function useSparqlQuery(ontology: Pick<OntologySummary, 'collection' | 'id'>) {
  return useMutation({
    mutationFn: async (query: string) =>
      unwrap(
        await api.POST('/api/ontologies/{collection}/{ontology_id}/sparql', {
          params: { path: { collection: ontology.collection, ontology_id: ontology.id } },
          body: { query },
        }),
      ),
  })
}

/** The key of an ontology in the picker and the URL: its collection and its id. */
export function ontologyKey(ontology: Pick<OntologySummary, 'collection' | 'id'>) {
  return `${ontology.collection}/${ontology.id}`
}

/** "collection — name", or the collection alone for its default ontology. */
export function ontologyLabel(ontology: OntologySummary) {
  return ontology.name ? `${ontology.collection_label} — ${ontology.name}` : ontology.collection_label
}

function pathParams(ontology: OntologyRef) {
  return { params: { path: { collection: ontology.collection, ontology_id: ontology.id } } }
}

/** Whether the search agent can use the model picked in the header (it must call tools). */
export function useSearchModel() {
  const settings = useSettings()
  return useQuery({
    queryKey: [...ontologyKeys.model, settings.data?.llm_provider, settings.data?.llm_model],
    queryFn: async () => unwrap(await api.GET('/api/ontology-search/model')),
    enabled: Boolean(settings.data),
  })
}

/** This session's conversation with the ontology; polled while a question is being answered elsewhere. */
export function useConversation(ontology: OntologyRef, { poll }: { poll: boolean }) {
  return useQuery({
    queryKey: ontologyKeys.conversation(ontology),
    queryFn: async () =>
      unwrap(await api.GET('/api/ontologies/{collection}/{ontology_id}/conversation', pathParams(ontology))),
    refetchInterval: (query) => (poll && query.state.data?.running ? 3000 : false),
  })
}

export function useResetConversation(ontology: OntologyRef) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async () =>
      unwrap(
        await api.DELETE('/api/ontologies/{collection}/{ontology_id}/conversation', pathParams(ontology)),
      ),
    onSuccess: () =>
      queryClient.setQueryData(ontologyKeys.conversation(ontology), { turns: [], running: false }),
  })
}

type AskOptions = {
  /** Called with each thing the agent does. */
  onLog: (message: string) => void
  signal?: AbortSignal
}

/** Asks the ontology a question; the agent's progress comes through `onLog`, then its answer. */
export async function askOntology(
  ontology: OntologyRef,
  body: Schemas['OntologyQuestion'],
  { onLog, signal }: AskOptions,
): Promise<OntologyTurn> {
  const stream = unwrap(
    await api.POST('/api/ontologies/{collection}/{ontology_id}/conversation', {
      ...pathParams(ontology),
      body,
      parseAs: 'stream',
      signal,
    }),
  )
  if (!stream) throw new ApiError(502, 'unexpected', 'The server sent no answer. Try again.')
  let turn: OntologyTurn | undefined
  await readEvents<SearchEvent>(stream, (events) => {
    for (const event of events) {
      if (event.type === 'log') onLog(event.message)
      else if (event.type === 'done') turn = event.turn
      else throw new ApiError(502, event.error.code, event.error.message)
    }
  })
  if (!turn) throw new ApiError(502, 'interrupted', 'The answer was cut off: it may still show up here.')
  return turn
}

/** {@link askOntology}; then the conversation and the impact footer are refreshed, even on failure. */
export function useAskOntology(ontology: OntologyRef) {
  const queryClient = useQueryClient()
  return useCallback(
    async (body: Schemas['OntologyQuestion'], options: AskOptions) => {
      try {
        return await askOntology(ontology, body, options)
      } finally {
        void queryClient.invalidateQueries({ queryKey: ontologyKeys.conversation(ontology) })
        void queryClient.invalidateQueries({ queryKey: askKeys.llmCalls(SEARCH_PAGE) })
      }
    },
    [ontology, queryClient],
  )
}
