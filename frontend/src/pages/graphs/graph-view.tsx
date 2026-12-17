import { Maximize } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { DataSet, Network, type Edge, type Node, type Options } from 'vis-network/standalone'

import type { GraphData } from '@/api/graphs'
import { Button } from '@/components/ui/button'
import { Spinner } from '@/components/ui/spinner'

/** The force layouts of the Streamlit page's pyvis graphs (cogmaps/graph/explorer.py). */
const LAYOUTS = {
  // Up to 100 chunks: a compact layout.
  knowledge: {
    gravitationalConstant: -10000,
    centralGravity: 0.3,
    springLength: 95,
    springConstant: 0.04,
    damping: 0.09,
    avoidOverlap: 0.1,
  },
  // Some 15 to 30 chunks, which a compact layout would clump together.
  methods: {
    gravitationalConstant: -6000,
    centralGravity: 0.2,
    springLength: 180,
    springConstant: 0.03,
    damping: 0.12,
    avoidOverlap: 0.8,
  },
}

type GraphViewProps = {
  data: GraphData
  layout: keyof typeof LAYOUTS
  edgeColor: string
  /** What the graph shows, for screen readers. */
  label: string
  selected: number | null
  onSelect: (node: number | null) => void
}

/**
 * A graph drawn with vis-network, the library behind pyvis. The layout settles once,
 * then physics stops so that nodes don't keep drifting. Clicking a node selects it.
 */
export function GraphView({ data, layout, edgeColor, label, selected, onSelect }: GraphViewProps) {
  const container = useRef<HTMLDivElement>(null)
  const network = useRef<Network | null>(null)
  const select = useRef(onSelect)
  const [settled, setSettled] = useState(false)

  useEffect(() => {
    select.current = onSelect
  }, [onSelect])

  useEffect(() => {
    const element = container.current
    if (!element) return
    const ink = getComputedStyle(element).color
    const nodes = new DataSet<Node>(
      data.nodes.map((node) =>
        node.kind === 'prompt'
          ? {
              id: node.id,
              label: 'Prompt',
              shape: 'box',
              color: { background: node.color, border: node.color },
              font: { color: '#fff8f4', size: 18, face: 'Inter Variable, sans-serif' },
              margin: { top: 10, right: 14, bottom: 10, left: 14 },
            }
          : {
              id: node.id,
              label: node.label,
              shape: 'dot',
              size: node.size ?? 12,
              color: {
                background: node.color,
                border: node.color,
                highlight: { background: node.color, border: ink },
                hover: { background: node.color, border: ink },
              },
              borderWidthSelected: 3,
              font: { color: ink, size: 13, face: 'DM Mono, monospace' },
            },
      ),
    )
    const edges = new DataSet<Edge>(
      data.edges.map((edge, i) => ({
        id: i,
        from: edge.source,
        to: edge.target,
        // As on the Streamlit page: the knowledge graph's edges are as thick as their
        // similarity; the methods graph's are scaled, so their differences show.
        ...(edge.weight === null || edge.weight === undefined
          ? {}
          : layout === 'knowledge'
            ? { width: edge.weight }
            : { value: edge.weight }),
      })),
    )
    const options: Options = {
      physics: {
        solver: 'barnesHut',
        barnesHut: LAYOUTS[layout],
        stabilization: { iterations: 1000, fit: true },
      },
      // The same drawing for the same data, every time it is shown.
      layout: { randomSeed: 7 },
      edges: { color: { color: edgeColor, highlight: edgeColor, hover: edgeColor, opacity: 0.55 } },
      interaction: { hover: true, tooltipDelay: 200 },
    }
    const net = new Network(element, { nodes, edges }, options)
    net.once('stabilizationIterationsDone', () => {
      net.setOptions({ physics: false })
      setSettled(true)
    })
    net.on('click', (params: { nodes: (number | string)[] }) => {
      const id = params.nodes[0]
      select.current(id === undefined ? null : Number(id))
    })
    network.current = net
    return () => {
      net.destroy()
      network.current = null
    }
  }, [data, layout, edgeColor])

  useEffect(() => {
    const net = network.current
    if (!net) return
    if (selected === null) net.unselectAll()
    else net.selectNodes([selected])
  }, [selected])

  return (
    <div className="relative overflow-hidden rounded-lg border bg-background">
      <div
        ref={container}
        role="img"
        aria-label={label}
        className="h-[28rem] w-full text-foreground sm:h-[36rem]"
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
