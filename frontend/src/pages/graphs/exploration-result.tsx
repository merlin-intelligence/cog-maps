import { Download, FileText, MousePointerClick } from 'lucide-react'
import { useState } from 'react'

import { graphFileUrl, type GraphData, type GraphExploration, type GraphFile } from '@/api/graphs'
import { PassageText } from '@/components/passage-text'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader } from '@/components/ui/card'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { methodLabel } from '@/lib/methods'
import { plural } from '@/lib/format'

import { EigenvalueChart } from './eigenvalue-chart'
import { GraphView } from './graph-view'
import { RankedChunks } from './ranked-chunks'

// The edge colours of the Streamlit page's graphs (cogmaps/config.py).
const KNOWLEDGE_EDGE_COLOR = '#8a6a50'
const METHODS_EDGE_COLOR = '#a82020'

const FILE_LABELS: Record<GraphFile['kind'], string> = {
  graph_html: 'Knowledge graph (.html)',
  methods_html: 'Methods graph (.html)',
  eigenvalues_png: 'Eigenvalues (.png)',
  analysis_txt: 'Analysis (.txt)',
  data_xlsx: 'Graph data (.xlsx)',
}

type Swatch = { label: string; color: string }

function Legend({ title, items }: { title: string; items: Swatch[] }) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-sm">
      <span className="font-mono text-xs tracking-[0.15em] text-muted-foreground uppercase">{title}</span>
      {items.map((item) => (
        <span key={item.label} className="flex min-w-0 items-center gap-1.5">
          <span className="size-2.5 shrink-0 rounded-full" style={{ background: item.color }} aria-hidden />
          <span className="truncate" title={item.label}>
            {item.label}
          </span>
        </span>
      ))}
    </div>
  )
}

function NodeDetails({ data, selected }: { data: GraphData; selected: number | null }) {
  const node = selected === null ? undefined : data.nodes.find((n) => n.id === selected)
  if (!node) {
    return (
      <p className="flex items-center gap-2 text-sm text-muted-foreground">
        <MousePointerClick className="size-4 shrink-0" aria-hidden />
        Click a node to read its passage.
      </p>
    )
  }
  if (node.kind === 'prompt') {
    return (
      <div className="space-y-2">
        <p className="font-mono text-xs tracking-[0.15em] text-muted-foreground uppercase">Prompt</p>
        <p className="text-sm">{node.text}</p>
      </div>
    )
  }
  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2">
        <span className="size-3 shrink-0 rounded-full" style={{ background: node.color }} aria-hidden />
        <span className="font-mono text-xs text-muted-foreground">Node {node.label}</span>
      </div>
      <p className="flex min-w-0 items-center gap-1.5">
        <FileText className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
        <span className="truncate font-mono text-[0.8rem]" title={node.filename ?? undefined}>
          {node.filename}
        </span>
        <span className="shrink-0 text-xs text-muted-foreground">· chunk {node.chunk_number ?? '—'}</span>
      </p>
      {node.methods.length > 0 ? (
        <div className="flex flex-wrap gap-1.5">
          {node.methods.map((method) => (
            <Badge key={method} variant="outline">
              {methodLabel(method)}
            </Badge>
          ))}
        </div>
      ) : null}
      <PassageText text={node.text} />
    </div>
  )
}

type GraphPanelProps = {
  data: GraphData
  layout: 'knowledge' | 'methods'
  edgeColor: string
  label: string
  legend: { title: string; items: Swatch[] }
}

function GraphPanel({ data, layout, edgeColor, label, legend }: GraphPanelProps) {
  const [selected, setSelected] = useState<number | null>(null)
  if (data.nodes.length <= 1) {
    return <p className="text-sm text-muted-foreground">No passage to draw in this graph.</p>
  }
  return (
    <div className="space-y-4">
      <Legend {...legend} />
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_20rem]">
        <GraphView
          data={data}
          layout={layout}
          edgeColor={edgeColor}
          label={label}
          selected={selected}
          onSelect={setSelected}
        />
        <aside
          aria-label="Selected node"
          aria-live="polite"
          className="rounded-lg border bg-card p-4 lg:max-h-[36rem] lg:overflow-y-auto"
        >
          <NodeDetails data={data} selected={selected} />
        </aside>
      </div>
    </div>
  )
}

function Downloads({ exploration }: { exploration: GraphExploration }) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="outline" size="sm">
          <Download />
          Download
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        {exploration.files.map((file) => (
          <DropdownMenuItem key={file.kind} asChild>
            <a href={graphFileUrl(exploration.id, file.kind)} download={file.filename}>
              {FILE_LABELS[file.kind]}
            </a>
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

/** An exploration: its two graphs, its spectrum and the passages the methods picked. */
export function ExplorationResult({
  exploration,
  collectionLabel,
}: {
  exploration: GraphExploration
  collectionLabel: string
}) {
  const passages = exploration.graph.nodes.filter((n) => n.kind === 'chunk').length
  const picked = exploration.ranked_chunks.length
  const promptSwatch = exploration.graph.nodes.find((n) => n.kind === 'prompt')
  const withPrompt = (items: Swatch[]) =>
    promptSwatch ? [{ label: 'Prompt', color: promptSwatch.color }, ...items] : items

  return (
    <section aria-label={`Graph: ${exploration.prompt}`}>
      <Card>
        <CardHeader className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0 space-y-1">
            <p className="font-mono text-xs tracking-[0.15em] text-muted-foreground uppercase">
              {collectionLabel}
            </p>
            <h2 className="font-heading text-xl leading-snug font-bold">{exploration.prompt}</h2>
            <p className="text-sm text-muted-foreground">
              {plural(passages, 'passage')} in the graph, {plural(picked, 'picked', 'picked')} by the
              selection methods.
            </p>
          </div>
          {exploration.files.length > 0 ? <Downloads exploration={exploration} /> : null}
        </CardHeader>
        <CardContent>
          <Tabs defaultValue="knowledge">
            <TabsList className="h-auto w-full flex-wrap justify-start sm:w-fit">
              <TabsTrigger value="knowledge">Knowledge graph</TabsTrigger>
              <TabsTrigger value="methods">Methods graph</TabsTrigger>
              <TabsTrigger value="eigenvalues">Eigenvalues</TabsTrigger>
              <TabsTrigger value="ranked">Ranked passages · {picked}</TabsTrigger>
            </TabsList>
            <TabsContent value="knowledge" className="pt-4">
              <GraphPanel
                data={exploration.graph}
                layout="knowledge"
                edgeColor={KNOWLEDGE_EDGE_COLOR}
                label={`Knowledge graph of ${plural(passages, 'passage')} around the prompt, coloured by document.`}
                legend={{
                  title: 'Documents',
                  items: withPrompt(
                    exploration.documents.map((d) => ({ label: d.filename, color: d.color })),
                  ),
                }}
              />
            </TabsContent>
            <TabsContent value="methods" className="pt-4">
              <GraphPanel
                data={exploration.methods_graph}
                layout="methods"
                edgeColor={METHODS_EDGE_COLOR}
                label={`Methods graph of the ${plural(picked, 'passage')} the selection methods picked, coloured by method.`}
                legend={{
                  title: 'Methods',
                  items: withPrompt(
                    Object.entries(exploration.method_colors).map(([method, color]) => ({
                      label: methodLabel(method),
                      color,
                    })),
                  ),
                }}
              />
            </TabsContent>
            <TabsContent value="eigenvalues" className="pt-4">
              <EigenvalueChart eigenvalues={exploration.eigenvalues} />
            </TabsContent>
            <TabsContent value="ranked" className="pt-4">
              <RankedChunks chunks={exploration.ranked_chunks} />
            </TabsContent>
          </Tabs>
        </CardContent>
      </Card>
    </section>
  )
}
