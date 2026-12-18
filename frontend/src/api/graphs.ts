import { useMutation } from '@tanstack/react-query'

import { api, unwrap, type Schemas } from './client'

export type GraphRequest = Schemas['GraphRequest']
export type GraphExploration = Schemas['GraphExploration']
export type GraphData = Schemas['GraphData']
export type GraphNode = Schemas['GraphNode']
export type RankedChunk = Schemas['RankedChunk']
export type GraphFile = Schemas['GraphFile']

/** Builds the knowledge and methods graphs of a collection around a prompt. */
export function useExplore() {
  return useMutation({
    mutationFn: async (body: GraphRequest) => unwrap(await api.POST('/api/graphs', { body })),
  })
}

/** Where to download one of an exploration's files (a plain link: the session cookie goes along). */
export function graphFileUrl(explorationId: string, kind: GraphFile['kind']) {
  return `/api/graphs/${encodeURIComponent(explorationId)}/files/${kind}`
}
