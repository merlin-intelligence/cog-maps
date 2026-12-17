import type { ColumnDef } from '@tanstack/react-table'
import { ChartColumn, TableIcon } from 'lucide-react'
import { useState } from 'react'

import type { AnalysedDocument } from '@/api/corpus'
import { DataTable } from '@/components/data-table'
import { Button } from '@/components/ui/button'
import { useWidth } from '@/hooks/use-width'
import { formatNumber } from '@/lib/format'

import { compactNumber, niceScale } from './chart-scale'

const HEIGHT = 260
/** Wider bars read as filled areas when there are only a few documents. */
const MAX_SLOT = 72
const MARGIN = { top: 16, right: 12, bottom: 24, left: 44 }

const columns: ColumnDef<AnalysedDocument>[] = [
  { accessorKey: 'title', header: 'Document' },
  { accessorKey: 'type', header: 'Type', cell: ({ getValue }) => String(getValue()).toUpperCase() },
  {
    accessorKey: 'length',
    header: 'Characters',
    cell: ({ getValue }) => (
      <span className="font-mono tabular-nums">{formatNumber(Number(getValue()))}</span>
    ),
  },
]

/** Every document's length, longest first, against the mean. */
export function LengthChart({ documents, mean }: { documents: AnalysedDocument[]; mean: number }) {
  const [view, setView] = useState<'chart' | 'table'>('chart')
  const [hovered, setHovered] = useState<number | null>(null)
  const [frame, chartWidth] = useWidth<HTMLDivElement>(720)
  const sorted = [...documents].sort((a, b) => b.length - a.length)

  const plotWidth = chartWidth - MARGIN.left - MARGIN.right
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom
  const { top, ticks } = niceScale(sorted[0]?.length ?? 0)
  const slot = Math.min(plotWidth / Math.max(sorted.length, 1), MAX_SLOT)
  // A 2px gap between bars while they are wide enough to keep one.
  const gap = slot >= 6 ? 2 : 0
  const y = (v: number) => MARGIN.top + plotHeight * (1 - v / top)
  const hoveredDoc = hovered === null ? undefined : sorted[hovered]

  return (
    <div className="space-y-3">
      <div className="flex justify-end">
        <Button
          variant="outline"
          size="sm"
          onClick={() => setView((current) => (current === 'chart' ? 'table' : 'chart'))}
        >
          {view === 'chart' ? <TableIcon /> : <ChartColumn />}
          {view === 'chart' ? 'Show as table' : 'Show as chart'}
        </Button>
      </div>
      {view === 'table' ? (
        <DataTable
          columns={columns}
          data={sorted}
          label="Document lengths"
          searchPlaceholder="Search documents"
          pageSize={10}
          empty="No document."
        />
      ) : (
        <div ref={frame} className="relative">
          <svg
            width={chartWidth}
            height={HEIGHT}
            className="block overflow-visible"
            role="img"
            aria-label={`Bar chart of the length of ${sorted.length} documents, longest first: from ${formatNumber(sorted[0]?.length ?? 0)} to ${formatNumber(sorted.at(-1)?.length ?? 0)} characters, mean ${formatNumber(Math.round(mean))}.`}
            onMouseLeave={() => setHovered(null)}
          >
            {ticks.map((tick) => (
              <g key={tick}>
                <line
                  x1={MARGIN.left}
                  x2={chartWidth - MARGIN.right}
                  y1={y(tick)}
                  y2={y(tick)}
                  className={tick === 0 ? 'stroke-muted-foreground/50' : 'stroke-border'}
                  strokeWidth={1}
                />
                <text
                  x={MARGIN.left - 8}
                  y={y(tick)}
                  dy="0.32em"
                  textAnchor="end"
                  className="fill-muted-foreground font-mono text-[11px]"
                >
                  {compactNumber(tick)}
                </text>
              </g>
            ))}
            {sorted.map((doc, i) => {
              const height = Math.max(plotHeight * (doc.length / top), doc.length > 0 ? 1 : 0)
              const width = Math.max(slot - gap, 0.5)
              const radius = width >= 8 ? 4 : 0
              const x = MARGIN.left + i * slot + gap / 2
              const yTop = MARGIN.top + plotHeight - height
              // Rounded at the data end only, square on the baseline.
              const path =
                radius > 0 && height > radius
                  ? `M${x},${yTop + height}V${yTop + radius}Q${x},${yTop} ${x + radius},${yTop}H${x + width - radius}Q${x + width},${yTop} ${x + width},${yTop + radius}V${yTop + height}Z`
                  : `M${x},${yTop + height}V${yTop}H${x + width}V${yTop + height}Z`
              return (
                <path
                  key={`${doc.title}-${i}`}
                  d={path}
                  className={hovered === i ? 'fill-primary' : 'fill-primary/75'}
                />
              )
            })}
            <line
              x1={MARGIN.left}
              x2={chartWidth - MARGIN.right}
              y1={y(mean)}
              y2={y(mean)}
              className="stroke-foreground"
              strokeWidth={1.5}
              strokeDasharray="5 4"
            />
            <text
              x={chartWidth - MARGIN.right}
              y={y(mean) - 6}
              textAnchor="end"
              className="fill-foreground text-[12px] font-medium"
            >
              Mean {formatNumber(Math.round(mean))}
            </text>
            <text x={MARGIN.left} y={HEIGHT - 4} className="fill-muted-foreground text-[11px]">
              Documents, longest first · characters
            </text>
            {/* Hit targets: a whole column per document. */}
            {sorted.map((doc, i) => (
              <rect
                key={`hit-${doc.title}-${i}`}
                x={MARGIN.left + i * slot}
                y={MARGIN.top}
                width={slot}
                height={plotHeight}
                fill="transparent"
                onMouseEnter={() => setHovered(i)}
              />
            ))}
          </svg>
          {hoveredDoc && hovered !== null ? (
            <div
              className="pointer-events-none absolute top-0 max-w-64 -translate-x-1/2 rounded-md border bg-popover px-2.5 py-1.5 text-xs shadow-md"
              style={{
                left: `${Math.min(Math.max(((MARGIN.left + (hovered + 0.5) * slot) / chartWidth) * 100, 12), 88)}%`,
              }}
            >
              <p className="truncate font-medium">{hoveredDoc.title}</p>
              <p className="text-muted-foreground">
                {hoveredDoc.type.toUpperCase()} ·{' '}
                <span className="font-mono text-foreground tabular-nums">
                  {formatNumber(hoveredDoc.length)}
                </span>{' '}
                characters
              </p>
            </div>
          ) : null}
        </div>
      )}
    </div>
  )
}
