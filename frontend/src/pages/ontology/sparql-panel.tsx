import type { ColumnDef } from '@tanstack/react-table'
import { CircleAlert, Play } from 'lucide-react'
import { useId, useMemo, useState } from 'react'

import { errorMessage } from '@/api/client'
import { useSparqlQuery, type OntologySummary, type SparqlResult } from '@/api/ontologies'
import { DataTable } from '@/components/data-table'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { Spinner } from '@/components/ui/spinner'
import { Textarea } from '@/components/ui/textarea'
import { formatNumber, plural } from '@/lib/format'

type Term = SparqlResult['rows'][number][string]
type Row = Record<string, Term | undefined>

const DEFAULT_QUERY = 'SELECT ?s ?p ?o WHERE {\n  ?s ?p ?o\n}\nLIMIT 50'

/** A value of a result row: IRIs in monospace, literals with their language or datatype. */
function TermCell({ term }: { term: Term | undefined }) {
  if (!term) return <span className="text-muted-foreground">—</span>
  if (term.type === 'uri') return <span className="font-mono text-[0.8rem] break-all">{term.value}</span>
  if (term.type === 'bnode')
    return <span className="font-mono text-[0.8rem] text-muted-foreground">_:{term.value}</span>
  const lang = term['xml:lang']
  const datatype = term.datatype?.split(/[#/]/).pop()
  return (
    <span className="break-words">
      {term.value}
      {lang || datatype ? (
        <span className="ml-1.5 font-mono text-xs text-muted-foreground">{lang ? `@${lang}` : datatype}</span>
      ) : null}
    </span>
  )
}

function Results({ result }: { result: SparqlResult }) {
  const columns = useMemo<ColumnDef<Row>[]>(
    () =>
      result.variables.map((variable) => ({
        id: variable,
        header: `?${variable}`,
        accessorFn: (row) => row[variable]?.value ?? '',
        cell: ({ row }) => <TermCell term={row.original[variable]} />,
        // Long IRIs wrap, instead of pushing the table wider than the page.
        meta: { className: 'min-w-40 align-top whitespace-normal' },
      })),
    [result.variables],
  )

  if (result.kind === 'boolean')
    return (
      <p className="text-sm">
        Answer: <span className="font-mono font-medium">{String(result.boolean)}</span>
      </p>
    )
  if (result.kind === 'graph')
    return (
      <div className="space-y-2">
        {result.truncated ? (
          <p className="text-sm text-muted-foreground">Truncated: the result is too long to show whole.</p>
        ) : null}
        <pre className="max-h-[32rem] overflow-auto rounded-lg border bg-background p-3 font-mono text-xs whitespace-pre-wrap">
          {result.turtle || '# No triples.'}
        </pre>
      </div>
    )
  return (
    <div className="space-y-2">
      <p className="text-sm text-muted-foreground">
        {result.truncated
          ? `The first ${formatNumber(result.max_rows)} rows: add a LIMIT, or narrow the query, to see the rest.`
          : plural(result.rows.length, 'row')}
      </p>
      <DataTable
        label="Query results"
        columns={columns}
        data={result.rows as Row[]}
        empty="No results."
        pageSize={25}
      />
    </div>
  )
}

/** Read-only SPARQL over the ontology's graph. */
export function SparqlPanel({ ontology }: { ontology: OntologySummary }) {
  const fieldId = useId()
  const hintId = useId()
  const [query, setQuery] = useState(DEFAULT_QUERY)
  const run = useSparqlQuery(ontology)
  const submit = () => {
    if (query.trim() && !run.isPending) run.mutate(query)
  }

  return (
    <div className="space-y-4">
      <div className="space-y-1.5">
        <Label htmlFor={fieldId}>SPARQL query</Label>
        <Textarea
          id={fieldId}
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
              event.preventDefault()
              submit()
            }
          }}
          rows={8}
          spellCheck={false}
          className="font-mono text-sm"
          aria-describedby={hintId}
        />
        <p id={hintId} className="text-sm text-muted-foreground">
          Read-only: SELECT, ASK, CONSTRUCT or DESCRIBE. Queries see this ontology only, as the default graph.
          Ctrl+Enter runs the query.
        </p>
      </div>
      <Button onClick={submit} disabled={!query.trim() || run.isPending}>
        {run.isPending ? <Spinner /> : <Play />}
        Run query
      </Button>
      {run.error ? (
        <Alert variant="destructive">
          <CircleAlert />
          <AlertDescription className="font-mono text-xs whitespace-pre-wrap">
            {errorMessage(run.error)}
          </AlertDescription>
        </Alert>
      ) : null}
      {run.data ? (
        <section aria-label="Query results" className="space-y-2">
          <Results result={run.data} />
        </section>
      ) : null}
    </div>
  )
}
