import { FileText } from 'lucide-react'
import { useState } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import type { Reference } from '@/api/ask'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { cn } from 'cn'

import { methodLabel } from './methods'

/** Long texts are clamped to a few lines until expanded. */
const LONG_TEXT = 420

type ReferenceCardProps = {
  reference: Reference
  /** The element id citations scroll to. */
  id: string
  highlighted: boolean
}

/** One chunk the answer was written from: where it comes from, how it was found, and its text. */
export function ReferenceCard({ reference, id, highlighted }: ReferenceCardProps) {
  const [expanded, setExpanded] = useState(false)
  const long = reference.text.length > LONG_TEXT

  return (
    <article
      id={id}
      tabIndex={-1}
      aria-label={`Reference ${reference.number}`}
      className={cn(
        'scroll-mt-20 rounded-lg border bg-card p-4 transition-shadow duration-500 outline-none',
        highlighted && 'ring-2 ring-primary/50',
        !reference.in_context && 'opacity-70',
      )}
    >
      <header className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <span className="flex size-6 shrink-0 items-center justify-center rounded-full bg-accent font-mono text-xs font-medium text-accent-foreground">
          {reference.number}
        </span>
        <span className="flex min-w-0 items-center gap-1.5">
          <FileText className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
          <span className="truncate font-mono text-[0.8rem]" title={reference.filename}>
            {reference.filename}
          </span>
          <span className="shrink-0 text-xs text-muted-foreground">· chunk {reference.chunk_number}</span>
        </span>
        <span className="ml-auto flex flex-wrap gap-1.5">
          {reference.found_by.includes('similarity') ? (
            <Badge variant="secondary">
              Similarity{reference.score !== null ? ` ${reference.score.toFixed(2)}` : ''}
            </Badge>
          ) : null}
          {reference.methods.map((method) => (
            <Badge key={method} variant="outline">
              {methodLabel(method)}
            </Badge>
          ))}
          {reference.found_by.includes('graph') && reference.methods.length === 0 ? (
            <Badge variant="outline">Graph</Badge>
          ) : null}
          {!reference.in_context ? (
            <Badge variant="destructive" title="Left out to stay within the model's context limit">
              Not read by the model
            </Badge>
          ) : null}
        </span>
      </header>
      <div
        className={cn(
          'reference-prose mt-3',
          long && !expanded && 'max-h-36 overflow-hidden mask-b-from-60% mask-b-to-100%',
        )}
      >
        {/* No raw HTML: documents may hold anything. */}
        <Markdown
          remarkPlugins={[remarkGfm]}
          components={{
            a: ({ href, children }) => (
              <a href={href} target="_blank" rel="noreferrer noopener">
                {children}
              </a>
            ),
          }}
        >
          {reference.text}
        </Markdown>
      </div>
      {long ? (
        <Button
          variant="link"
          size="sm"
          className="mt-1 h-auto px-0"
          onClick={() => setExpanded((value) => !value)}
          aria-expanded={expanded}
        >
          {expanded ? 'Show less' : 'Show more'}
        </Button>
      ) : null}
    </article>
  )
}
