import { FileText } from 'lucide-react'

import type { RankedChunk } from '@/api/graphs'
import { PassageText } from '@/components/passage-text'
import { Badge } from '@/components/ui/badge'
import { methodLabel } from '@/lib/methods'

/** The chunks the selection methods picked, those most of them agree on first. */
export function RankedChunks({ chunks }: { chunks: RankedChunk[] }) {
  if (chunks.length === 0) {
    return <p className="text-sm text-muted-foreground">No selection method picked any passage.</p>
  }
  return (
    <ol className="space-y-3">
      {chunks.map((chunk) => (
        <li key={chunk.rank}>
          <article aria-label={`Rank ${chunk.rank}`} className="rounded-lg border bg-card p-4">
            <header className="flex flex-wrap items-center gap-x-3 gap-y-2">
              <span className="flex size-6 shrink-0 items-center justify-center rounded-full bg-accent font-mono text-xs font-medium text-accent-foreground">
                {chunk.rank}
              </span>
              <span className="flex min-w-0 items-center gap-1.5">
                <FileText className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
                <span className="truncate font-mono text-[0.8rem]" title={chunk.filename}>
                  {chunk.filename}
                </span>
                <span className="shrink-0 text-xs text-muted-foreground">
                  · chunk {chunk.chunk_number ?? '—'}
                </span>
              </span>
              <span className="ml-auto flex flex-wrap gap-1.5">
                <Badge variant="secondary" title="How many of the three selection methods picked it">
                  {chunk.score}/3 methods
                </Badge>
                {chunk.methods.map((method) => (
                  <Badge key={method} variant="outline">
                    {methodLabel(method)}
                  </Badge>
                ))}
              </span>
            </header>
            {chunk.themes.length > 0 ? (
              <p className="mt-2 font-mono text-xs text-muted-foreground">
                Themes: {chunk.themes.join(', ')}
              </p>
            ) : null}
            <PassageText text={chunk.text} className="mt-3" />
          </article>
        </li>
      ))}
    </ol>
  )
}
