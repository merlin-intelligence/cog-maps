import type { ColumnDef } from '@tanstack/react-table'
import { Leaf } from 'lucide-react'
import { useMemo } from 'react'

import { useLlmCalls, type LLMCall } from '@/api/ask'
import { DataTable } from '@/components/data-table'
import { formatNumber, plural } from '@/lib/format'

type Metric = 'energy_kwh' | 'gwp_kgco2eq' | 'wcf_l' | 'pe_mj' | 'adpe_kgsbeq'

/** Units shown, with the factor from the API's unit (kWh, kg, L, MJ). */
const UNITS: Record<Metric, { scale: number; unit: string }> = {
  energy_kwh: { scale: 1e3, unit: 'Wh' },
  gwp_kgco2eq: { scale: 1e3, unit: 'gCO₂eq' },
  wcf_l: { scale: 1e3, unit: 'mL' },
  pe_mj: { scale: 1e3, unit: 'kJ' },
  adpe_kgsbeq: { scale: 1e3, unit: 'gSbeq' },
}

function format(value: number | null | undefined, metric: Metric): string {
  if (value === null || value === undefined) return '—'
  const { scale, unit } = UNITS[metric]
  // Three significant digits, without trailing zeros: 0.4, 12.3, 400.
  return `${(value * scale).toLocaleString('en-GB', { maximumSignificantDigits: 3 })} ${unit}`
}

const columns: ColumnDef<LLMCall>[] = [
  {
    accessorKey: 'timestamp',
    header: 'Time',
    cell: ({ row }) => <span className="tabular-nums">{row.original.timestamp.slice(11, 19)}</span>,
  },
  {
    accessorKey: 'model',
    header: 'Model',
    cell: ({ row }) => <span className="font-mono text-xs">{row.original.model}</span>,
  },
  {
    accessorKey: 'input_tokens',
    header: 'Tokens in',
    cell: ({ row }) => <span className="tabular-nums">{formatNumber(row.original.input_tokens)}</span>,
    meta: { align: 'right' },
  },
  {
    accessorKey: 'output_tokens',
    header: 'Tokens out',
    cell: ({ row }) => <span className="tabular-nums">{formatNumber(row.original.output_tokens)}</span>,
    meta: { align: 'right' },
  },
  {
    accessorKey: 'latency_s',
    header: 'Latency',
    cell: ({ row }) => <span className="tabular-nums">{row.original.latency_s.toFixed(1)} s</span>,
    meta: { align: 'right' },
  },
  ...(['energy_kwh', 'gwp_kgco2eq', 'wcf_l'] as const).map((metric): ColumnDef<LLMCall> => ({
    accessorKey: metric,
    header: { energy_kwh: 'Energy', gwp_kgco2eq: 'GHG', wcf_l: 'Water' }[metric],
    cell: ({ row }) => <span className="tabular-nums">{format(row.original[metric], metric)}</span>,
    meta: { align: 'right' },
  })),
]

/** The environmental impact of the language model requests made from a page, this session. */
export function LlmImpactsFooter({ page }: { page: string }) {
  const calls = useLlmCalls(page)
  return <LlmImpacts calls={calls.data} />
}

/** The environmental impact of these language model requests. */
export function LlmImpacts({ calls }: { calls: LLMCall[] | undefined }) {
  const list = useMemo(() => calls ?? [], [calls])

  const estimated = list.filter((c) => c.energy_kwh !== null)
  // Some requests without an estimate: the totals only cover part of them, a lower bound.
  const partial = estimated.length > 0 && estimated.length < list.length
  const total = (metric: Metric) => {
    if (estimated.length === 0) return '—'
    const text = format(
      estimated.reduce((sum, c) => sum + (c[metric] ?? 0), 0),
      metric,
    )
    return partial ? `≥ ${text}` : text
  }
  const inputTokens = list.reduce((sum, c) => sum + c.input_tokens, 0)
  const cachedTokens = list.reduce((sum, c) => sum + c.cached_tokens, 0)

  return (
    <section aria-labelledby="llm-impacts-heading" className="space-y-4 border-t pt-8">
      <h2
        id="llm-impacts-heading"
        className="flex items-center gap-2 font-mono text-xs tracking-[0.18em] text-muted-foreground uppercase"
      >
        <Leaf className="size-3.5" aria-hidden />
        Environmental impact of language model requests
      </h2>
      {list.length === 0 ? (
        <p className="text-sm text-muted-foreground">No request made from this page yet in this session.</p>
      ) : (
        <>
          <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {(
              [
                ['Energy', 'energy_kwh', plural(list.length, 'request')],
                ['GHG emissions', 'gwp_kgco2eq', 'global warming potential'],
                ['Water', 'wcf_l', 'usage-phase consumption'],
                ['Primary energy', 'pe_mj', 'PE'],
              ] as const
            ).map(([label, metric, hint]) => (
              <div key={metric} className="rounded-lg border bg-card px-4 py-3">
                <dt className="text-xs text-muted-foreground">{label}</dt>
                <dd className="font-heading text-xl font-bold tabular-nums">{total(metric)}</dd>
                <dd className="text-xs text-muted-foreground">{hint}</dd>
              </div>
            ))}
          </dl>
          <DataTable
            label="Language model requests"
            columns={columns}
            data={list}
            pageSize={10}
            initialSorting={[{ id: 'timestamp', desc: true }]}
            empty=""
          />
          <p className="text-xs text-muted-foreground">
            Estimates from{' '}
            <a
              href="https://ecologits.ai"
              target="_blank"
              rel="noreferrer"
              className="underline underline-offset-2"
            >
              EcoLogits
            </a>{' '}
            (usage and embodied hardware), Scaleway Paris datacentre with the French electricity mix.
            {estimated.length < list.length
              ? ' — : no estimate (local Ollama model or unknown model size).'
              : ''}
            {inputTokens > 0
              ? ` Prompt cache: ${formatNumber(cachedTokens)} of ${formatNumber(inputTokens)} input tokens (${Math.round(
                  (100 * cachedTokens) / inputTokens,
                )}%) served from the provider's cache.`
              : ''}
          </p>
        </>
      )}
    </section>
  )
}
