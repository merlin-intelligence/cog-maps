import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import { linkCitations } from './citations'

type AnswerMarkdownProps = {
  answer: string
  /** Called when a citation is clicked, with the reference number. */
  onCite: (reference: number) => void
}

/**
 * The language model's answer as Markdown. No raw HTML is rendered (react-markdown's default):
 * the answer may quote documents, which may hold anything.
 */
export function AnswerMarkdown({ answer, onCite }: AnswerMarkdownProps) {
  return (
    <div className="answer-prose">
      <Markdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => {
            const cite = href?.match(/^#cite-(\d+)$/)
            if (cite) {
              const reference = Number(cite[1])
              return (
                <button
                  type="button"
                  onClick={() => onCite(reference)}
                  className="mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded-full bg-accent px-1.5 align-text-top font-mono text-[0.7rem] font-medium text-accent-foreground hover:bg-primary hover:text-primary-foreground"
                  aria-label={`Reference ${reference}`}
                >
                  {children}
                </button>
              )
            }
            return (
              <a href={href} target="_blank" rel="noreferrer noopener">
                {children}
              </a>
            )
          },
        }}
      >
        {linkCitations(answer)}
      </Markdown>
    </div>
  )
}
