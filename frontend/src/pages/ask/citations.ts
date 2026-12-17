/**
 * Turns the answer's citations into links: "[Chunk 2]" → "[2](#cite-2)",
 * "[Chunk 1, Chunk 3]" or "[Chunks 1 and 3]" → one link per number.
 */
export function linkCitations(answer: string): string {
  return answer.replace(/\[((?:[^\]]*?\b)?Chunks?\b[^\]]*)\]/gi, (_match, inner: string) =>
    inner.replace(/Chunks?\s*/gi, '').replace(/\d+/g, (n) => `[${n}](#cite-${n})`),
  )
}
