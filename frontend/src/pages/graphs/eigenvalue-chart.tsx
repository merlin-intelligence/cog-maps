import { ChartLine, TableIcon } from 'lucide-react'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'

/** Eigenvalues shown: the first ones tell how the graph splits; the rest is noise. */
const SHOWN = 20
/** Below this, an eigenvalue counts as zero: one per group of passages linked together. */
const NEAR_ZERO = 1e-3

const WIDTH = 640
const HEIGHT = 300
const MARGIN = { top: 28, right: 16, bottom: 44, left: 48 }

function niceMax(value: number) {
  return Math.max(0.25, Math.ceil(value * 4) / 4)
}

function formatValue(value: number) {
  return value.toLocaleString('en-GB', { maximumFractionDigits: 3, minimumFractionDigits: 3 })
}

/** The spectrum of the graph's normalised Laplacian: its first eigenvalues, smallest first. */
export function EigenvalueChart({ eigenvalues }: { eigenvalues: number[] }) {
  const [view, setView] = useState<'chart' | 'table'>('chart')
  const [hovered, setHovered] = useState<number | null>(null)
  const values = eigenvalues.slice(0, SHOWN)
  const nearZero = eigenvalues.filter((v) => v < NEAR_ZERO).length

  if (values.length === 0) {
    return <p className="text-sm text-muted-foreground">The graph is empty: there is no spectrum to show.</p>
  }

  const plotWidth = WIDTH - MARGIN.left - MARGIN.right
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom
  const top = niceMax(Math.max(...values))
  const step = plotWidth / values.length
  const x = (i: number) => MARGIN.left + step * (i + 0.5)
  const y = (v: number) => MARGIN.top + plotHeight * (1 - v / top)
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * top)
  const path = values.map((v, i) => `${i === 0 ? 'M' : 'L'}${x(i)},${y(v)}`).join(' ')

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <p className="max-w-2xl text-sm text-muted-foreground">
          {nearZero === 1
            ? 'One eigenvalue is near zero: the passages form a single connected group.'
            : `${nearZero} eigenvalues are near zero: the passages form ${nearZero} groups not linked to each other.`}{' '}
          A gap after the first values marks how clearly the graph splits.
        </p>
        <Button
          variant="outline"
          size="sm"
          onClick={() => setView((current) => (current === 'chart' ? 'table' : 'chart'))}
        >
          {view === 'chart' ? <TableIcon /> : <ChartLine />}
          {view === 'chart' ? 'Show as table' : 'Show as chart'}
        </Button>
      </div>

      {view === 'table' ? (
        <div className="max-w-sm rounded-lg border">
          <Table aria-label="Eigenvalues of the graph Laplacian">
            <TableHeader>
              <TableRow>
                <TableHead>Index</TableHead>
                <TableHead className="text-right">Eigenvalue</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {values.map((value, i) => (
                <TableRow key={i}>
                  <TableCell className="font-mono">{i + 1}</TableCell>
                  <TableCell className="text-right font-mono tabular-nums">{formatValue(value)}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      ) : (
        <div className="relative w-full max-w-3xl">
          <svg
            viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
            className="w-full overflow-visible text-muted-foreground"
            role="img"
            aria-label={`Line chart of the first ${values.length} eigenvalues of the graph Laplacian, from ${formatValue(values[0]!)} to ${formatValue(values.at(-1)!)}.`}
            onMouseLeave={() => setHovered(null)}
          >
            {nearZero > 0 ? (
              <g>
                <rect
                  x={MARGIN.left}
                  y={MARGIN.top}
                  width={step * Math.min(nearZero, values.length)}
                  height={plotHeight}
                  className="fill-muted"
                />
                <text x={MARGIN.left + 6} y={MARGIN.top - 8} className="fill-muted-foreground text-[11px]">
                  Near zero
                </text>
              </g>
            ) : null}
            {ticks.map((tick) => (
              <g key={tick}>
                <line
                  x1={MARGIN.left}
                  x2={WIDTH - MARGIN.right}
                  y1={y(tick)}
                  y2={y(tick)}
                  className="stroke-border"
                  strokeWidth={1}
                />
                <text
                  x={MARGIN.left - 8}
                  y={y(tick)}
                  dy="0.32em"
                  textAnchor="end"
                  className="fill-muted-foreground font-mono text-[11px]"
                >
                  {tick.toFixed(2)}
                </text>
              </g>
            ))}
            {values.map((_, i) => (
              <text
                key={i}
                x={x(i)}
                y={HEIGHT - MARGIN.bottom + 18}
                textAnchor="middle"
                className="fill-muted-foreground font-mono text-[11px]"
              >
                {i + 1}
              </text>
            ))}
            <text
              x={MARGIN.left + plotWidth / 2}
              y={HEIGHT - 6}
              textAnchor="middle"
              className="fill-muted-foreground text-[12px]"
            >
              Eigenvalue index (smallest first)
            </text>
            {hovered !== null ? (
              <line
                x1={x(hovered)}
                x2={x(hovered)}
                y1={MARGIN.top}
                y2={MARGIN.top + plotHeight}
                className="stroke-foreground/30"
                strokeWidth={1}
              />
            ) : null}
            <path d={path} fill="none" className="stroke-primary" strokeWidth={2} strokeLinejoin="round" />
            {values.map((value, i) => (
              <circle
                key={i}
                cx={x(i)}
                cy={y(value)}
                r={hovered === i ? 5.5 : 4}
                className="fill-primary stroke-card"
                strokeWidth={2}
              />
            ))}
            {/* Hit targets: a whole column per point, wider than the point itself. */}
            {values.map((_, i) => (
              <rect
                key={i}
                x={x(i) - step / 2}
                y={MARGIN.top}
                width={step}
                height={plotHeight}
                fill="transparent"
                onMouseEnter={() => setHovered(i)}
              />
            ))}
          </svg>
          {hovered !== null ? (
            <div
              className="pointer-events-none absolute -translate-x-1/2 -translate-y-full rounded-md border bg-popover px-2.5 py-1.5 text-xs shadow-md"
              style={{
                left: `${(x(hovered) / WIDTH) * 100}%`,
                top: `${(y(values[hovered]!) / HEIGHT) * 100}%`,
                marginTop: -10,
              }}
            >
              <span className="text-muted-foreground">Eigenvalue {hovered + 1}</span>{' '}
              <span className="font-mono font-medium tabular-nums">{formatValue(values[hovered]!)}</span>
            </div>
          ) : null}
        </div>
      )}
    </div>
  )
}
