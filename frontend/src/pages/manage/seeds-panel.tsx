import type { ColumnDef } from '@tanstack/react-table'
import { Sprout, Trash2 } from 'lucide-react'
import { useMemo } from 'react'

import { errorMessage } from '@/api/client'
import { useDeleteSeed, useSeeds, type SeedSummary } from '@/api/collections'
import { ConfirmDialog } from '@/components/confirm-dialog'
import { DataTable } from '@/components/data-table'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { formatNumber } from '@/lib/format'

import { runDeletion } from './deletion-toasts'

/** The seed ontologies, shared by every collection: administrators only. */
export function SeedsPanel() {
  const seeds = useSeeds()
  const { mutateAsync: deleteSeed } = useDeleteSeed()

  const columns = useMemo<ColumnDef<SeedSummary>[]>(
    () => [
      {
        accessorKey: 'id',
        header: 'Seed',
        cell: ({ row }) => (
          <span className="flex items-center gap-2">
            <Sprout className="size-4 shrink-0 text-muted-foreground" aria-hidden />
            <span className="font-mono text-[0.8rem] break-all">{row.original.id}</span>
          </span>
        ),
      },
      {
        accessorKey: 'triples',
        header: 'Triples',
        cell: ({ row }) => <span className="tabular-nums">{formatNumber(row.original.triples)}</span>,
        meta: { align: 'right', className: 'w-28' },
      },
      {
        accessorKey: 'indexed_entities',
        header: 'Indexed',
        cell: ({ row }) => {
          const value = row.original.indexed_entities
          return value === null ? (
            <span className="text-muted-foreground">—</span>
          ) : (
            <span className="tabular-nums">{formatNumber(value)}</span>
          )
        },
        meta: { align: 'right', className: 'w-28' },
      },
      {
        id: 'actions',
        header: () => <span className="sr-only">Actions</span>,
        enableSorting: false,
        meta: { align: 'right', className: 'w-14' },
        cell: ({ row }) => {
          const { id } = row.original
          return (
            <ConfirmDialog
              trigger={
                <Button variant="ghost" size="icon-sm" aria-label={`Delete seed ${id}`}>
                  <Trash2 />
                </Button>
              }
              title={`Delete the seed “${id}”?`}
              description={
                <>
                  <p>
                    Its graph <span className="font-mono text-foreground">urn:olaf:seed:{id}</span> is removed
                    from Oxigraph, and its semantic index from Qdrant.
                  </p>
                  <p>
                    Ontologies keep the seed terms they reused, but later builds and reasoning runs no longer
                    see it.
                  </p>
                </>
              }
              confirmLabel="Delete seed"
              onConfirm={() =>
                runDeletion(deleteSeed(id), (report) => ({
                  title: `Seed ${id} deleted.`,
                  steps: report.steps,
                }))
              }
            />
          )
        },
      },
    ],
    [deleteSeed],
  )

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-lg">Seed ontologies</CardTitle>
        <CardDescription>
          Reference ontologies shared by every collection's ontologies, whichever collection is selected
          above.
        </CardDescription>
      </CardHeader>
      <CardContent>
        {seeds.isError ? (
          <Alert variant="destructive">
            <AlertDescription>{errorMessage(seeds.error)}</AlertDescription>
          </Alert>
        ) : seeds.data ? (
          <DataTable
            label="Seed ontologies"
            columns={columns}
            data={seeds.data}
            empty="No seed ontology is loaded."
            initialSorting={[{ id: 'id', desc: false }]}
          />
        ) : (
          <Skeleton className="h-24" />
        )}
      </CardContent>
    </Card>
  )
}
