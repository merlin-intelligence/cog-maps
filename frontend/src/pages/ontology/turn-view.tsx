import { ChevronDown, CircleAlert, CircleCheck, CircleX, FileText } from 'lucide-react'
import { useMemo, useRef, useState } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import type { OntologyTurn } from '@/api/ontologies'
import { PassageText } from '@/components/passage-text'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { plural } from '@/lib/format'
import { cn } from 'cn'

import { ONTOLOGY_COLORS, linkChunkCitations } from './model'
import { OntologyGraphView } from './ontology-graph-view'

type Evidence = 'ontology' | 'chunks' | 'trace'

/** The answer as Markdown (never raw HTML), its chunk citations as numbered buttons. */
function AnswerText({ turn, onCite }: { turn: OntologyTurn; onCite: (chunk: number) => void }) {
  const text = useMemo(
    () => linkChunkCitations(turn.answer, new Map(turn.chunks.map((c, i) => [c.id.toLowerCase(), i + 1]))),
    [turn],
  )
  if (!turn.answer.trim()) return <p className="text-muted-foreground italic">The agent gave no answer.</p>
  return (
    <div className="answer-prose">
      <Markdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ href, children }) => {
            const cite = href?.match(/^#chunk-(\d+)$/)
            if (cite) {
              const chunk = Number(cite[1])
              return (
                <button
                  type="button"
                  onClick={() => onCite(chunk)}
                  className="mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded-full bg-accent px-1.5 align-text-top font-mono text-[0.7rem] font-medium text-accent-foreground hover:bg-primary hover:text-primary-foreground"
                  aria-label={`Chunk ${chunk}`}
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
        {text}
      </Markdown>
    </div>
  )
}

function Swatch({ color, label, ring }: { color: string; label: string; ring?: boolean }) {
  return (
    <span className="flex items-center gap-1.5">
      <span
        className="size-2.5 shrink-0 rounded-full"
        style={{ background: color, boxShadow: ring ? `0 0 0 2px ${ONTOLOGY_COLORS.highlight}` : undefined }}
        aria-hidden
      />
      {label}
    </span>
  )
}

function OntologyEvidence({ turn }: { turn: OntologyTurn }) {
  const [neighbours, setNeighbours] = useState(true)
  if (turn.graph_error)
    return (
      <Alert variant="destructive">
        <CircleAlert />
        <AlertDescription>
          The part of the ontology used could not be drawn: {turn.graph_error}
        </AlertDescription>
      </Alert>
    )
  const graph = neighbours ? turn.graph : turn.focus_graph
  if (!graph)
    return (
      <p className="text-sm text-muted-foreground">
        The agent used no entity of this ontology for this answer.
      </p>
    )
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-sm">
          <span className="text-muted-foreground">
            {plural(turn.focus.length, 'entity', 'entities')} used
          </span>
          <Swatch color={ONTOLOGY_COLORS.class} label="Class" />
          <Swatch color={ONTOLOGY_COLORS.individual} label="Individual" />
          <Swatch color="transparent" label="Used by the agent" ring />
        </div>
        <Tabs
          value={neighbours ? 'neighbours' : 'used'}
          onValueChange={(v) => setNeighbours(v === 'neighbours')}
        >
          <TabsList aria-label="Entities shown">
            <TabsTrigger value="neighbours">With neighbours</TabsTrigger>
            <TabsTrigger value="used">Used only</TabsTrigger>
          </TabsList>
        </Tabs>
      </div>
      <OntologyGraphView
        data={graph}
        label={`The ${plural(graph.nodes.length, 'entity', 'entities')} behind the answer`}
      />
    </div>
  )
}

function ChunksEvidence({ turn, open }: { turn: OntologyTurn; open: number | null }) {
  if (!turn.chunks.length)
    return <p className="text-sm text-muted-foreground">The agent read no source chunk for this answer.</p>
  return (
    <ol className="space-y-3">
      {turn.chunks.map((chunk, i) => (
        <li
          key={chunk.id}
          data-chunk={i + 1}
          className={cn(
            'scroll-mt-24 rounded-lg border bg-background p-3 transition-shadow',
            open === i + 1 && 'ring-2 ring-primary/60',
          )}
        >
          <div className="mb-2 flex flex-wrap items-center gap-2 text-sm">
            <span className="inline-flex h-5 min-w-5 items-center justify-center rounded-full bg-accent px-1.5 font-mono text-[0.7rem] font-medium text-accent-foreground">
              {i + 1}
            </span>
            <FileText className="size-4 text-muted-foreground" aria-hidden />
            <span className="font-medium break-all">{chunk.filename || 'Unknown document'}</span>
            <span className="text-muted-foreground">· chunk {chunk.chunk_number}</span>
            {chunk.cited ? <Badge variant="secondary">Cited</Badge> : null}
          </div>
          <PassageText text={chunk.text} />
        </li>
      ))}
    </ol>
  )
}

function TraceEvidence({ turn }: { turn: OntologyTurn }) {
  return (
    <div className="space-y-4 text-sm">
      {turn.sparql_queries.length ? (
        <section className="space-y-2">
          <h4 className="font-medium">SPARQL queries</h4>
          {turn.sparql_queries.map((q, i) => (
            <div key={i} className="space-y-1">
              <pre className="overflow-x-auto rounded-lg border bg-background p-3 font-mono text-xs whitespace-pre-wrap">
                {q.query}
              </pre>
              {q.ok ? null : <p className="text-xs text-destructive">Failed: {q.result}</p>}
            </div>
          ))}
        </section>
      ) : null}
      <section className="space-y-2">
        <h4 className="font-medium">Tool calls ({turn.tool_calls.length})</h4>
        {turn.tool_calls.length ? (
          <ul className="space-y-1 rounded-lg border bg-background p-3 font-mono text-xs">
            {turn.tool_calls.map((call, i) => (
              <li key={i} className="flex gap-2">
                {call.ok ? (
                  <CircleCheck className="mt-px size-3.5 shrink-0 text-primary" aria-label="Succeeded" />
                ) : (
                  <CircleX className="mt-px size-3.5 shrink-0 text-destructive" aria-label="Failed" />
                )}
                <span className="break-all">{call.call}</span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-muted-foreground">None.</p>
        )}
      </section>
    </div>
  )
}

/** A question, the agent's answer, and what it used for it: the ontology, the chunks, its trace. */
export function TurnView({ turn, latest }: { turn: OntologyTurn; latest: boolean }) {
  const [open, setOpen] = useState(latest)
  const [evidence, setEvidence] = useState<Evidence>('ontology')
  const [cited, setCited] = useState<number | null>(null)
  const article = useRef<HTMLElement>(null)

  const cite = (chunk: number) => {
    setOpen(true)
    setEvidence('chunks')
    setCited(chunk)
    // Once the chunks are shown.
    requestAnimationFrame(() =>
      article.current
        ?.querySelector(`[data-chunk="${chunk}"]`)
        ?.scrollIntoView({ behavior: 'smooth', block: 'start' }),
    )
  }

  return (
    <article ref={article} className="space-y-4" aria-label={turn.question}>
      <p className="ml-auto w-fit max-w-[85%] rounded-2xl rounded-br-sm bg-accent px-4 py-2.5 whitespace-pre-wrap text-accent-foreground">
        {turn.question}
      </p>
      <div className="space-y-3 rounded-xl border bg-card p-5">
        <AnswerText turn={turn} onCite={cite} />
        <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-3">
          <span className="font-mono text-xs text-muted-foreground">{turn.model}</span>
          <Button variant="ghost" size="sm" onClick={() => setOpen(!open)} aria-expanded={open}>
            What the agent used
            <ChevronDown className={cn('transition-transform', open && 'rotate-180')} />
          </Button>
        </div>
        {open ? (
          <Tabs value={evidence} onValueChange={(v) => setEvidence(v as Evidence)}>
            <TabsList aria-label="What the agent used">
              <TabsTrigger value="ontology">Ontology</TabsTrigger>
              <TabsTrigger value="chunks">Chunks ({turn.chunks.length})</TabsTrigger>
              <TabsTrigger value="trace">Trace</TabsTrigger>
            </TabsList>
            <TabsContent value="ontology" className="pt-3">
              <OntologyEvidence turn={turn} />
            </TabsContent>
            <TabsContent value="chunks" className="pt-3">
              <ChunksEvidence turn={turn} open={cited} />
            </TabsContent>
            <TabsContent value="trace" className="pt-3">
              <TraceEvidence turn={turn} />
            </TabsContent>
          </Tabs>
        ) : null}
      </div>
    </article>
  )
}
