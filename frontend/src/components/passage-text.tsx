import { useState } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import { Button } from '@/components/ui/button'
import { cn } from 'cn'

/** Long texts are clamped to a few lines until expanded. */
const LONG_TEXT = 420

/** A passage of the corpus, as Markdown (never raw HTML: documents may hold anything), clamped when long. */
export function PassageText({ text, className }: { text: string; className?: string }) {
  const [expanded, setExpanded] = useState(false)
  const long = text.length > LONG_TEXT

  return (
    <div className={className}>
      <div
        className={cn(
          'reference-prose',
          long && !expanded && 'max-h-36 overflow-hidden mask-b-from-60% mask-b-to-100%',
        )}
      >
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
          {text}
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
    </div>
  )
}
