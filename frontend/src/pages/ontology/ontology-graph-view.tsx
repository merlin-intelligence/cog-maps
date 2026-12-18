import { Maximize } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { DataSet, Network, type Edge, type Node, type Options } from 'vis-network/standalone'

import type { OntologyGraphData } from '@/api/ontologies'
import { Button } from '@/components/ui/button'
import { Spinner } from '@/components/ui/spinner'

import { ONTOLOGY_COLORS } from './model'

/** What a node's tooltip says: its label, then its details. Plain text: vis-network doesn't parse strings. */
function tooltip(node: OntologyGraphData['nodes'][number]) {
  return [node.label, ...node.details].join('\n')
}

/**
 * The part of an ontology an answer is built on: classes as ellipses, individuals as dots,
 * the entities the agent used with a thick border. Subclass links are dashed; links the
 * reasoner inferred, dotted and faded.
 */
export function OntologyGraphView({ data, label }: { data: OntologyGraphData; label: string }) {
  const container = useRef<HTMLDivElement>(null)
  const network = useRef<Network | null>(null)
  const [settled, setSettled] = useState(false)

  useEffect(() => {
    const element = container.current
    if (!element) return
    setSettled(false)
    const ink = getComputedStyle(element).color
    const nodes = new DataSet<Node>(
      data.nodes.map((node) => {
        const color = ONTOLOGY_COLORS[node.kind]
        return {
          id: node.id,
          label: node.label,
          title: tooltip(node),
          shape: node.kind === 'class' ? 'ellipse' : 'dot',
          size: node.highlighted ? 18 : 12,
          borderWidth: node.highlighted ? 4 : 1,
          color: {
            background: color,
            border: node.highlighted ? ONTOLOGY_COLORS.highlight : color,
            highlight: { background: color, border: ink },
            hover: { background: color, border: ink },
          },
          font:
            node.kind === 'class'
              ? { color: '#fff8f4', size: 13, face: 'Inter Variable, sans-serif' }
              : { color: ink, size: 13, face: 'Inter Variable, sans-serif' },
        }
      }),
    )
    const edges = new DataSet<Edge>(
      data.edges.map((edge, i) => ({
        id: i,
        from: edge.source,
        to: edge.target,
        label: edge.kind === 'inferred' ? `${edge.label} (inferred)` : edge.label,
        dashes: edge.kind === 'subclass' ? true : edge.kind === 'inferred' ? [2, 6] : false,
        ...(edge.kind === 'inferred'
          ? { width: 1, color: { color: ONTOLOGY_COLORS.edge, opacity: 0.45 } }
          : {}),
      })),
    )
    const options: Options = {
      physics: {
        solver: 'barnesHut',
        barnesHut: {
          gravitationalConstant: -8000,
          centralGravity: 0.25,
          springLength: 140,
          springConstant: 0.04,
          damping: 0.1,
          avoidOverlap: 0.4,
        },
        stabilization: { iterations: 800, fit: true },
      },
      layout: { randomSeed: 7 },
      edges: {
        arrows: { to: { enabled: true, scaleFactor: 0.5 } },
        color: { color: ONTOLOGY_COLORS.edge, highlight: ONTOLOGY_COLORS.edge, hover: ONTOLOGY_COLORS.edge },
        font: { size: 11, color: ink, strokeWidth: 3, strokeColor: '#fffdfb', face: 'DM Mono, monospace' },
        smooth: { enabled: true, type: 'dynamic', roundness: 0.5 },
      },
      interaction: { hover: true, tooltipDelay: 200 },
    }
    const net = new Network(element, { nodes, edges }, options)
    net.once('stabilizationIterationsDone', () => {
      net.setOptions({ physics: false })
      setSettled(true)
    })
    network.current = net
    return () => {
      net.destroy()
      network.current = null
    }
  }, [data])

  return (
    <div className="relative overflow-hidden rounded-lg border bg-background">
      <div
        ref={container}
        role="img"
        aria-label={label}
        className="h-[26rem] w-full text-foreground sm:h-[32rem]"
      />
      {settled ? (
        <Button
          variant="outline"
          size="sm"
          className="absolute top-3 right-3 bg-background/90"
          onClick={() => network.current?.fit({ animation: true })}
        >
          <Maximize />
          Fit to view
        </Button>
      ) : (
        <div
          className="absolute inset-0 flex items-center justify-center gap-2 bg-background/80 text-sm text-muted-foreground"
          role="status"
        >
          <Spinner />
          Laying out the graph…
        </div>
      )}
    </div>
  )
}
