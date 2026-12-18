import type { ColumnDef } from '@tanstack/react-table'
import { RefreshCw, Sprout, Trash2 } from 'lucide-react'
import { useMemo, useState } from 'react'

import { errorMessage } from '@/api/client'
import { useDeleteSeed, useSeeds, type SeedSummary } from '@/api/collections'
import { useReindexSeed, useRunningSeedTask, useSeedTask } from '@/api/seeds'
import { ConfirmDialog } from '@/components/confirm-dialog'
import { DataTable } from '@/components/data-table'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { formatNumber } from '@/lib/format'

import { runDeletion } from './deletion-toasts'
import { SeedLoader, SeedTaskStatus } from './seed-loader'

/** The seed ontologies, shared by every collection: administrators only. */
export function SeedsPanel() {
  const seeds = useSeeds()
  const { mutateAsync: deleteSeed } = useDeleteSeed()
  const reindex = useReindexSeed()
  // The task started here, or one already running (started before a reload).
  const [startedId, setStartedId] = useState<string | null>(null)
  const [dismissed, setDismissed] = useState<string | null>(null)
  const running = useRunningSeedTask()
  const taskId = startedId ?? running.data?.id ?? null
  const task = useSeedTask(taskId ?? undefined)
  const busy = task.data?.status === 'running' || reindex.isPending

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
        meta: { align: 'right', className: 'w-24' },
        cell: ({ row }) => {
          const { id } = row.original
          return (
            <span className="inline-flex">
              <Button
                variant="ghost"
                size="icon-sm"
                aria-label={`Reindex seed ${id}`}
                title="Rebuild its semantic index from Oxigraph"
                disabled={busy}
                onClick={() =>
                  reindex.mutate(id, {
                    onSuccess: (started) => {
                      setDismissed(null)
                      setStartedId(started.id)
                    },
                  })
                }
              >
                <RefreshCw />
              </Button>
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
                      Its graph <span className="font-mono text-foreground">urn:olaf:seed:{id}</span> is
                      removed from Oxigraph, and its semantic index from Qdrant.
                    </p>
                    <p>
                      Ontologies keep the seed terms they reused, but later builds and reasoning runs no
                      longer see it.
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
            </span>
          )
        },
      },
    ],
    [deleteSeed, reindex, busy],
  )

  return (
    <Card>
      <CardHeader className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1.5">
          <CardTitle className="text-lg">Seed ontologies</CardTitle>
          <CardDescription>
            Reference ontologies shared by every collection's ontologies, whichever collection is selected
            above. A build reuses the terms of the seeds selected for it.
          </CardDescription>
        </div>
        <SeedLoader
          seedIds={seeds.data?.map((seed) => seed.id) ?? []}
          disabled={busy}
          onStarted={(started) => {
            setDismissed(null)
            setStartedId(started.id)
          }}
        />
      </CardHeader>
      <CardContent className="space-y-4">
        {taskId && dismissed !== taskId ? (
          <SeedTaskStatus taskId={taskId} onDismiss={() => setDismissed(taskId)} />
        ) : null}
        {reindex.error ? (
          <Alert variant="destructive">
            <AlertDescription>{errorMessage(reindex.error)}</AlertDescription>
          </Alert>
        ) : null}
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
