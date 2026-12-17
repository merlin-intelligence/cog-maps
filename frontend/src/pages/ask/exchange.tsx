import { Check, Copy, Download, RotateCcw, Search, Sparkles } from 'lucide-react'
import { useState, type ReactNode } from 'react'

import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { Spinner } from '@/components/ui/spinner'

import { AnswerMarkdown } from './answer-markdown'
import { exchangeAsText, type ExchangeState } from './exchange-state'
import { ReferenceCard } from './reference-card'

function download(exchange: ExchangeState) {
  const name =
    exchange.question
      .replace(/[^\w\s-]/g, '')
      .trim()
      .replace(/\s+/g, '_')
      .slice(0, 30) || 'answer'
  const url = URL.createObjectURL(new Blob([exchangeAsText(exchange)], { type: 'text/plain;charset=utf-8' }))
  const link = document.createElement('a')
  link.href = url
  link.download = `answer_${name}.txt`
  link.click()
  URL.revokeObjectURL(url)
}

type ExchangeProps = {
  exchange: ExchangeState
  /** Asks the language model again, after a failed answer. */
  onRetry: () => void
}

export function Exchange({ exchange, onRetry }: ExchangeProps) {
  const [highlighted, setHighlighted] = useState<number | null>(null)
  const [copied, setCopied] = useState(false)
  const { context, answer, status } = exchange
  const writing = status === 'answering'
  const refId = (n: number) => `ref-${exchange.key}-${n}`

  const cite = (n: number) => {
    const element = document.getElementById(refId(n))
    if (!element) return
    element.scrollIntoView({ behavior: 'smooth', block: 'center' })
    element.focus({ preventScroll: true })
    setHighlighted(n)
    window.setTimeout(() => setHighlighted((current) => (current === n ? null : current)), 1600)
  }

  const copy = async () => {
    if (!answer) return
    await navigator.clipboard.writeText(answer)
    setCopied(true)
    window.setTimeout(() => setCopied(false), 1500)
  }

  return (
    <section aria-label={`Question: ${exchange.question}`} className="space-y-4">
      <Card>
        <CardHeader>
          <p className="font-mono text-xs tracking-[0.15em] text-muted-foreground uppercase">
            {exchange.collectionLabel}
          </p>
          <h2 className="font-heading text-xl leading-snug font-bold">{exchange.question}</h2>
        </CardHeader>
        <CardContent className="space-y-4">
          {status === 'searching' ? (
            <Progress icon={Search}>Searching the collection…</Progress>
          ) : writing && !answer ? (
            <Progress icon={Sparkles}>
              Writing the answer from {context?.references.length ?? 0} references…
            </Progress>
          ) : null}
          {status === 'searching' || (writing && !answer) ? (
            <div className="space-y-2" aria-hidden>
              <Skeleton className="h-4 w-11/12" />
              <Skeleton className="h-4 w-full" />
              <Skeleton className="h-4 w-4/5" />
            </div>
          ) : null}
          {status === 'failed' ? (
            <Alert variant="destructive">
              <AlertDescription className="flex flex-wrap items-center justify-between gap-3">
                <span>{exchange.error}</span>
                {context ? (
                  <Button variant="outline" size="sm" onClick={onRetry}>
                    <RotateCcw />
                    Try again
                  </Button>
                ) : null}
              </AlertDescription>
            </Alert>
          ) : null}
          {answer ? (
            <div className="border-l-2 border-primary pl-5" aria-busy={writing}>
              <AnswerMarkdown answer={answer} onCite={cite} />
            </div>
          ) : null}
          {answer && writing ? <Progress icon={Sparkles}>Writing…</Progress> : null}
          {answer && status === 'done' ? (
            <>
              <div className="flex flex-wrap items-center gap-2 border-t pt-4">
                <span className="mr-auto font-mono text-xs text-muted-foreground">{exchange.model}</span>
                <Button variant="ghost" size="sm" onClick={() => void copy()}>
                  {copied ? <Check /> : <Copy />}
                  {copied ? 'Copied' : 'Copy answer'}
                </Button>
                <Button variant="ghost" size="sm" onClick={() => download(exchange)}>
                  <Download />
                  Download with references
                </Button>
              </div>
            </>
          ) : null}
        </CardContent>
      </Card>
      {context && context.references.length > 0 ? (
        <div className="space-y-3">
          <h3 className="font-mono text-xs tracking-[0.18em] text-muted-foreground uppercase">
            References · {context.references.length}
          </h3>
          {context.references.map((reference) => (
            <ReferenceCard
              key={reference.number}
              id={refId(reference.number)}
              reference={reference}
              highlighted={highlighted === reference.number}
            />
          ))}
        </div>
      ) : null}
    </section>
  )
}

function Progress({ icon: Icon, children }: { icon: typeof Search; children: ReactNode }) {
  return (
    <p className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
      <Spinner />
      <Icon className="size-4" aria-hidden />
      {children}
    </p>
  )
}
