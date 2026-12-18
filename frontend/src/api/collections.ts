import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'

import { api, unwrap, type Schemas } from './client'

export type CollectionSummary = Schemas['CollectionSummary']
export type CollectionDetail = Schemas['CollectionDetail']
export type DocumentInfo = Schemas['DocumentInfo']
export type DocumentDay = Schemas['DocumentDay']
export type SeedSummary = Schemas['SeedSummary']
export type DeletionReport = Schemas['DeletionReport']
export type DocumentsDeleted = Schemas['DocumentsDeleted']

export const collectionKeys = {
  all: ['collections'] as const,
  list: () => [...collectionKeys.all, 'list'] as const,
  detail: (id: string) => [...collectionKeys.all, 'detail', id] as const,
  documents: (id: string) => [...collectionKeys.all, 'documents', id] as const,
  seeds: ['seeds'] as const,
}

/** The caller's own collections and the public ones. */
export function useCollections() {
  return useQuery({
    queryKey: collectionKeys.list(),
    queryFn: async () => unwrap(await api.GET('/api/collections')),
  })
}

export function useCollection(id: string | undefined) {
  return useQuery({
    queryKey: collectionKeys.detail(id ?? ''),
    queryFn: async () =>
      unwrap(await api.GET('/api/collections/{collection}', { params: { path: { collection: id! } } })),
    enabled: Boolean(id),
  })
}

/** Every document of the collection by filename, with the days its chunks were added. */
export function useDocuments(id: string | undefined) {
  return useQuery({
    queryKey: collectionKeys.documents(id ?? ''),
    queryFn: async () =>
      unwrap(
        await api.GET('/api/collections/{collection}/documents', { params: { path: { collection: id! } } }),
      ),
    enabled: Boolean(id),
  })
}

export function useSeeds(enabled = true) {
  return useQuery({
    queryKey: collectionKeys.seeds,
    queryFn: async () => unwrap(await api.GET('/api/seeds')),
    enabled,
  })
}

/** After any deletion: every collection read may have changed (counts, ontologies, lists). */
function useInvalidateCollections() {
  const queryClient = useQueryClient()
  return () => queryClient.invalidateQueries({ queryKey: collectionKeys.all })
}

export function useDeleteDocuments(collection: string) {
  const invalidate = useInvalidateCollections()
  return useMutation({
    /**
     * A whole document (`filename`), what of it was added on `date` (both), or everything
     * added on `date` (no `filename`).
     */
    mutationFn: async ({ filename, date }: { filename?: string; date?: string }) => {
      if (filename !== undefined)
        return unwrap(
          await api.DELETE('/api/collections/{collection}/documents/{filename}', {
            params: { path: { collection, filename }, query: date ? { date } : {} },
          }),
        )
      if (!date) throw new Error('A filename, a date, or both are needed.')
      return unwrap(
        await api.DELETE('/api/collections/{collection}/documents', {
          params: { path: { collection }, query: { date } },
        }),
      )
    },
    onSettled: invalidate,
  })
}

export function useDeleteCollection() {
  const queryClient = useQueryClient()
  const invalidate = useInvalidateCollections()
  return useMutation({
    mutationFn: async (collection: string) =>
      unwrap(await api.DELETE('/api/collections/{collection}', { params: { path: { collection } } })),
    onSuccess: (_report, collection) => {
      // Forget it at once, so no page picks it again while the list reloads.
      queryClient.setQueryData<CollectionSummary[]>(collectionKeys.list(), (list) =>
        list?.filter((c) => c.id !== collection),
      )
      queryClient.removeQueries({ queryKey: collectionKeys.detail(collection) })
    },
    onSettled: invalidate,
  })
}

export function useDeleteOntology(collection: string) {
  const invalidate = useInvalidateCollections()
  return useMutation({
    mutationFn: async (ontologyId: string) =>
      unwrap(
        await api.DELETE('/api/collections/{collection}/ontologies/{ontology_id}', {
          params: { path: { collection, ontology_id: ontologyId } },
        }),
      ),
    onSettled: invalidate,
  })
}

export function useDeleteSeed() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: async (seedId: string) =>
      unwrap(await api.DELETE('/api/seeds/{seed_id}', { params: { path: { seed_id: seedId } } })),
    onSettled: () => queryClient.invalidateQueries({ queryKey: collectionKeys.seeds }),
  })
}
