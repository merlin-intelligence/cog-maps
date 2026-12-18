/** The colours of the ontology graphs: classes, individuals, focus and edges (as METHOD_COLORS in cogmaps/config.py). */
export const ONTOLOGY_COLORS = {
  class: '#4a7fa8',
  individual: '#2e6b3a',
  highlight: '#c44a28',
  edge: '#8a6a50',
}

/** A chunk id as the agent cites it: cog-maps' Qdrant UUIDs, or integers (as cogmaps/ontology/search_agent.py). */
const CHUNK_ID = /\bchunk[\s:#]+([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|\d+)\b/gi

/**
 * Turns the agent's citations into numbered links to the chunks shown under the answer:
 * "[chunk 1f…, doc report.pdf]" → "[1](#chunk-1)". `numbers` gives each chunk id its number.
 * A citation of a chunk that isn't shown stays as written.
 */
export function linkChunkCitations(answer: string, numbers: Map<string, number>): string {
  return answer.replace(/\[([^[\]]*\bchunk[\s:#]+[^[\]]*)\](?!\()/gi, (match, inner: string) => {
    const links = [...inner.matchAll(CHUNK_ID)]
      .map((m) => numbers.get(m[1]!.toLowerCase()))
      .filter((n): n is number => n !== undefined)
      .map((n) => `[${n}](#chunk-${n})`)
    return links.length ? links.join(' ') : match
  })
}
