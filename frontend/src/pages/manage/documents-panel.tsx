import type { ColumnDef } from '@tanstack/react-table'
import { FileText, Trash2 } from 'lucide-react'
import { useId, useMemo } from 'react'

import { errorMessage } from '@/api/client'
import { useDeleteDocuments, useDocuments, type CollectionDetail, type DocumentInfo } from '@/api/collections'
import { ConfirmDialog } from '@/components/confirm-dialog'
import { DataTable } from '@/components/data-table'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Label } from '@/components/ui/label'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectSeparator,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Skeleton } from '@/components/ui/skeleton'
import { formatLongDate, formatNumber, formatShortDate, plural } from '@/lib/format'

import { runDeletion } from './deletion-toasts'

const ALL_DATES = 'all'

type DocumentsPanelProps = {
  collection: CollectionDetail
  /** Only the documents added on that day (YYYY-MM-DD); every document when undefined. */
  date: string | undefined
  onDateChange: (date: string | undefined) => void
}

/** A document as shown: its chunks in scope (the filtered day, or all of them). */
type DocumentRow = DocumentInfo & { chunksInScope: number }

/** The days documents were added to the collection, newest first, with how many documents each. */
function ingestionDays(documents: DocumentInfo[]): { date: string; documents: number }[] {
  const counts = new Map<string, number>()
  for (const doc of documents)
    for (const day of doc.days) if (day.date) counts.set(day.date, (counts.get(day.date) ?? 0) + 1)
  return [...counts]
    .map(([date, count]) => ({ date, documents: count }))
    .sort((a, b) => b.date.localeCompare(a.date))
}

/** The collection's documents by name, optionally only those added on one day, to review and delete. */
export function DocumentsPanel({ collection, date, onDateChange }: DocumentsPanelProps) {
  const filterId = useId()
  const documents = useDocuments(collection.id)
  const { mutateAsync: deleteDocuments } = useDeleteDocuments(collection.id)

  const all = useMemo(() => documents.data ?? [], [documents.data])
  const days = useMemo(() => ingestionDays(all), [all])
  // A day from the URL that no document has (any more): show everything.
  const activeDate = date && days.some((d) => d.date === date) ? date : undefined

  const rows = useMemo<DocumentRow[]>(
    () =>
      all.flatMap((doc) => {
        if (!activeDate) return [{ ...doc, chunksInScope: doc.chunks }]
        const day = doc.days.find((d) => d.date === activeDate)
        return day ? [{ ...doc, chunksInScope: day.chunks }] : []
      }),
    [all, activeDate],
  )
  const chunksInScope = rows.reduce((sum, d) => sum + d.chunksInScope, 0)

  const columns = useMemo<ColumnDef<DocumentRow>[]>(() => {
    const base: ColumnDef<DocumentRow>[] = [
      {
        accessorKey: 'filename',
        header: 'Document',
        cell: ({ row }) => (
          <span className="flex items-start gap-2">
            <FileText className="mt-0.5 size-4 shrink-0 text-muted-foreground" aria-hidden />
            <span className="min-w-0">
              <span className="block font-mono text-[0.8rem] break-all">{row.original.filename}</span>
              {/* Small screens: the dates go under the name instead of in their own column. */}
              <span className="mt-0.5 block text-xs text-muted-foreground sm:hidden">
                {row.original.days
                  .map((day) => (day.date ? formatShortDate(day.date) : 'Unknown date'))
                  .join(' · ')}
              </span>
            </span>
          </span>
        ),
        meta: { className: 'whitespace-normal' },
      },
      {
        id: 'added',
        header: 'Added on',
        // Sorts by the latest day it was added.
        accessorFn: (doc) => doc.days.at(-1)?.date ?? '',
        cell: ({ row }) => (
          <span className="flex flex-wrap gap-x-2 gap-y-0.5 text-muted-foreground">
            {row.original.days.map((day) => (
              <span
                key={day.date ?? 'undated'}
                className={day.date === activeDate ? 'font-medium text-foreground' : undefined}
              >
                {day.date ? formatShortDate(day.date) : 'Unknown date'}
              </span>
            ))}
          </span>
        ),
        meta: { className: 'hidden w-44 whitespace-normal sm:table-cell' },
        enableGlobalFilter: false,
      },
      {
        accessorKey: 'chunksInScope',
        header: 'Chunks',
        cell: ({ row }) => <span className="tabular-nums">{formatNumber(row.original.chunksInScope)}</span>,
        meta: { align: 'right', className: 'w-24' },
        enableGlobalFilter: false,
      },
    ]
    if (!collection.can_modify) return base
    return [
      ...base,
      {
        id: 'actions',
        header: () => <span className="sr-only">Actions</span>,
        enableSorting: false,
        meta: { align: 'right', className: 'w-14' },
        cell: ({ row }) => {
          const { filename, chunks, chunksInScope: inScope, days: docDays } = row.original
          const onlyThatDay = activeDate !== undefined && docDays.length > 1
          return (
            <ConfirmDialog
              trigger={
                <Button variant="ghost" size="icon-sm" aria-label={`Delete ${filename}`}>
                  <Trash2 />
                </Button>
              }
              title="Delete this document?"
              description={
                onlyThatDay ? (
                  <>
                    <p>
                      The {plural(inScope, 'chunk')} of{' '}
                      <span className="font-mono break-all text-foreground">{filename}</span> added on{' '}
                      {formatLongDate(activeDate)} will be removed from{' '}
                      <strong className="text-foreground">{collection.label}</strong>.
                    </p>
                    <p>The {plural(chunks - inScope, 'chunk')} added on other days are kept.</p>
                  </>
                ) : (
                  <p>
                    <span className="font-mono break-all text-foreground">{filename}</span> and its{' '}
                    {plural(chunks, 'chunk')} will be removed from{' '}
                    <strong className="text-foreground">{collection.label}</strong>.
                  </p>
                )
              }
              confirmLabel="Delete document"
              onConfirm={() =>
                runDeletion(
                  deleteDocuments(onlyThatDay ? { filename, date: activeDate } : { filename }),
                  () => ({
                    title: `${filename} deleted.`,
                  }),
                )
              }
            />
          )
        },
      },
    ]
  }, [collection.can_modify, collection.label, activeDate, deleteDocuments])

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-lg">Documents</CardTitle>
        <CardDescription>
          {documents.data
            ? `${plural(rows.length, 'document')} · ${plural(chunksInScope, 'chunk')}` +
              (activeDate ? ` added on ${formatLongDate(activeDate)}.` : '.')
            : 'Loading…'}
        </CardDescription>
        {days.length > 0 ? (
          <CardAction className="flex items-center gap-2">
            <Label htmlFor={filterId} className="sr-only sm:not-sr-only">
              Added on
            </Label>
            <Select
              value={activeDate ?? ALL_DATES}
              onValueChange={(value) => onDateChange(value === ALL_DATES ? undefined : value)}
            >
              <SelectTrigger id={filterId} className="w-48">
                <SelectValue />
              </SelectTrigger>
              <SelectContent position="popper" align="end">
                <SelectItem value={ALL_DATES}>Any date</SelectItem>
                <SelectSeparator />
                {days.map((day) => (
                  <SelectItem key={day.date} value={day.date}>
                    {formatShortDate(day.date)}
                    <span className="text-muted-foreground">· {plural(day.documents, 'doc')}</span>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </CardAction>
        ) : null}
      </CardHeader>
      <CardContent className="space-y-4">
        {documents.isError ? (
          <Alert variant="destructive">
            <AlertDescription>{errorMessage(documents.error)}</AlertDescription>
          </Alert>
        ) : documents.data ? (
          <DataTable
            label={activeDate ? `Documents added on ${formatLongDate(activeDate)}` : 'Documents'}
            columns={columns}
            data={rows}
            searchPlaceholder={all.length > 8 ? 'Filter documents by name' : undefined}
            initialSorting={[{ id: 'filename', desc: false }]}
            empty={`${collection.label} has no documents.`}
          />
        ) : (
          <div className="space-y-2" aria-label="Loading documents">
            <Skeleton className="h-9" />
            <Skeleton className="h-9" />
            <Skeleton className="h-9" />
          </div>
        )}
        {collection.can_modify && activeDate && rows.length > 1 ? (
          <div className="flex justify-end">
            <ConfirmDialog
              trigger={
                <Button variant="destructive">
                  <Trash2 />
                  Delete everything added on {formatShortDate(activeDate)}
                </Button>
              }
              title={`Delete everything added on ${formatLongDate(activeDate)}?`}
              description={
                <p>
                  {plural(chunksInScope, 'chunk')} from {plural(rows.length, 'document')} will be removed from{' '}
                  <strong className="text-foreground">{collection.label}</strong>. What was added on other
                  days is kept.
                </p>
              }
              confirmLabel={`Delete ${plural(chunksInScope, 'chunk')}`}
              onConfirm={() =>
                runDeletion(deleteDocuments({ date: activeDate }), (result) => ({
                  title: `${plural(result.documents, 'document')} deleted.`,
                }))
              }
            />
          </div>
        ) : null}
        {!collection.can_modify ? (
          <p className="text-sm text-muted-foreground">
            Read-only: only administrators can delete documents from public collections.
          </p>
        ) : null}
      </CardContent>
    </Card>
  )
}
