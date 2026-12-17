import { useQuery } from '@tanstack/react-query'

import { api, unwrap, type Schemas } from './client'

export type CorpusAnalysis = Schemas['CorpusAnalysis']
export type AnalysedDocument = Schemas['AnalysedDocument']
export type TopicModel = Schemas['TopicModel']
export type TopicCluster = Schemas['TopicCluster']

export const corpusKeys = {
  // Under the collections key: deleting from a collection refreshes its analysis too.
  analysis: (collection: string) => ['collections', 'analysis', collection] as const,
}

/** Inventory, sizes, topics and near-duplicates of a collection's documents (heavy: kept a while). */
export function useCorpusAnalysis(collection: string | undefined) {
  return useQuery({
    queryKey: corpusKeys.analysis(collection ?? ''),
    queryFn: async () =>
      unwrap(
        await api.GET('/api/collections/{collection}/analysis', {
          params: { path: { collection: collection! } },
        }),
      ),
    enabled: Boolean(collection),
    staleTime: 2 * 60_000,
  })
}

/** The word cloud image of a collection (the session cookie goes along with an <img>). */
export function wordcloudUrl(collection: string) {
  return `/api/collections/${encodeURIComponent(collection)}/analysis/wordcloud`
}
