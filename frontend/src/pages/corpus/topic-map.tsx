import { ChevronDown } from 'lucide-react'
import { useState } from 'react'

import type { AnalysedDocument, TopicModel } from '@/api/corpus'
import { plural } from '@/lib/format'
import { cn } from 'cn'

const SIZE = 420
// Room for the axis titles, and so no point sits on the frame.
const PAD = 36

type Placed = AnalysedDocument & { cluster: number; x: number; y: number }

function isPlaced(doc: AnalysedDocument): doc is Placed {
  return doc.cluster !== null && doc.x !== null && doc.y !== null
}

/**
 * Documents on the plane of their embeddings' first two principal components, and the
 * topic clusters. Up to 20 clusters can't each get a colour that stays distinguishable,
 * so points stay neutral and the cluster picked in the list (or hovered) stands out.
 */
export function TopicMap({ documents, topics }: { documents: AnalysedDocument[]; topics: TopicModel }) {
  const [selected, setSelected] = useState<number>(topics.clusters[0]?.index ?? 0)
  const [previewed, setPreviewed] = useState<number | null>(null)
  const [hovered, setHovered] = useState<Placed | null>(null)
  const [open, setOpen] = useState<number | null>(null)
  const active = previewed ?? selected

  const placed = documents.filter(isPlaced)
  const xs = placed.map((d) => d.x)
  const ys = placed.map((d) => d.y)
  const [minX, maxX, minY, maxY] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
  const sx = (v: number) => PAD + ((v - minX) / (maxX - minX || 1)) * (SIZE - 2 * PAD)
  const sy = (v: number) => SIZE - PAD - ((v - minY) / (maxY - minY || 1)) * (SIZE - 2 * PAD)
  const largest = Math.max(...topics.clusters.map((c) => c.size), 1)
  const label = (index: number) => topics.clusters.find((c) => c.index === index)?.label ?? ''
  // The active cluster's points drawn last, on top.
  const ordered = [...placed].sort((a, b) => Number(a.cluster === active) - Number(b.cluster === active))

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,26rem)_minmax(0,1fr)]">
      <div className="relative mx-auto w-full max-w-md">
        <svg
          viewBox={`0 0 ${SIZE} ${SIZE}`}
          className="w-full rounded-lg border bg-background"
          role="img"
          aria-label={`Map of ${placed.length} documents by meaning; cluster ${active + 1} (${label(active)}) highlighted.`}
          onMouseLeave={() => setHovered(null)}
        >
          {ordered.map((doc, i) => {
            const on = doc.cluster === active
            return (
              <circle
                key={`${doc.title}-${i}`}
                cx={sx(doc.x)}
                cy={sy(doc.y)}
                r={on ? 5.5 : 4}
                className={cn(on ? 'fill-primary' : 'fill-muted-foreground/35', 'stroke-background')}
                strokeWidth={on ? 2 : 1}
                onMouseEnter={() => setHovered(doc)}
              />
            )
          })}
          <text x={SIZE / 2} y={SIZE - 4} textAnchor="middle" className="fill-muted-foreground text-[11px]">
            Principal component 1
          </text>
          <text
            transform={`translate(10 ${SIZE / 2}) rotate(-90)`}
            textAnchor="middle"
            className="fill-muted-foreground text-[11px]"
          >
            Principal component 2
          </text>
        </svg>
        {hovered ? (
          <div
            className="pointer-events-none absolute max-w-60 -translate-x-1/2 -translate-y-full rounded-md border bg-popover px-2.5 py-1.5 text-xs shadow-md"
            style={{
              left: `${(sx(hovered.x) / SIZE) * 100}%`,
              top: `${(sy(hovered.y) / SIZE) * 100}%`,
              marginTop: -10,
            }}
          >
            <p className="truncate font-medium">{hovered.title}</p>
            <p className="truncate text-muted-foreground">
              Cluster {hovered.cluster + 1} · {label(hovered.cluster)}
            </p>
          </div>
        ) : null}
      </div>

      <ul className="space-y-1.5" aria-label="Topic clusters" onMouseLeave={() => setPreviewed(null)}>
        {topics.clusters.map((cluster) => {
          const titles = documents.filter((d) => d.cluster === cluster.index).map((d) => d.title)
          const isActive = cluster.index === active
          const isOpen = open === cluster.index
          return (
            <li
              key={cluster.index}
              className={cn('rounded-lg border', isActive ? 'border-primary/50 bg-accent/40' : 'bg-card')}
            >
              <div className="flex items-center gap-2 p-2.5">
                <button
                  type="button"
                  className="flex min-w-0 flex-1 items-center gap-3 text-left"
                  aria-pressed={cluster.index === selected}
                  onClick={() => setSelected(cluster.index)}
                  onMouseEnter={() => setPreviewed(cluster.index)}
                  onFocus={() => setPreviewed(cluster.index)}
                  onBlur={() => setPreviewed(null)}
                >
                  <span className="w-7 shrink-0 font-mono text-xs text-muted-foreground">
                    #{cluster.index + 1}
                  </span>
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-sm font-medium" title={cluster.label}>
                      {cluster.label}
                    </span>
                    <span className="mt-1 flex items-center gap-2">
                      <span className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
                        <span
                          className={cn(
                            'block h-full rounded-full',
                            isActive ? 'bg-primary' : 'bg-muted-foreground/40',
                          )}
                          style={{ width: `${(cluster.size / largest) * 100}%` }}
                        />
                      </span>
                      <span className="w-16 shrink-0 text-right font-mono text-xs text-muted-foreground tabular-nums">
                        {plural(cluster.size, 'doc')}
                      </span>
                    </span>
                  </span>
                </button>
                <button
                  type="button"
                  className="rounded p-1 text-muted-foreground hover:bg-muted hover:text-foreground"
                  aria-expanded={isOpen}
                  aria-label={`${isOpen ? 'Hide' : 'Show'} the documents of cluster ${cluster.index + 1}`}
                  onClick={() => setOpen(isOpen ? null : cluster.index)}
                >
                  <ChevronDown className={cn('size-4 transition-transform', isOpen && 'rotate-180')} />
                </button>
              </div>
              {isOpen ? (
                <ul className="space-y-0.5 border-t px-3 py-2 text-sm">
                  {titles.map((title, i) => (
                    <li key={`${title}-${i}`} className="truncate" title={title}>
                      {title}
                    </li>
                  ))}
                </ul>
              ) : null}
            </li>
          )
        })}
      </ul>
    </div>
  )
}
