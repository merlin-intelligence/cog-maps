import { Trash2 } from 'lucide-react'

import { useDeleteCollection, type CollectionDetail } from '@/api/collections'
import { ConfirmDialog } from '@/components/confirm-dialog'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { plural } from '@/lib/format'

import { runDeletion } from './deletion-toasts'

type DeleteEverythingProps = {
  collection: CollectionDetail
  /** Called once the collection is gone. */
  onDeleted: () => void
}

/** The first choice under the picker: delete the collection, its documents and its ontologies at once. */
export function DeleteEverything({ collection, onDeleted }: DeleteEverythingProps) {
  const { mutateAsync: deleteCollection } = useDeleteCollection()
  if (!collection.can_modify) return null
  const ontologyCount = collection.ontologies.length
  const ontologies = plural(ontologyCount, 'ontology', 'ontologies')

  return (
    <Card size="sm" className="ring-destructive/25">
      <CardContent className="flex flex-wrap items-center justify-between gap-4">
        <div className="min-w-0 space-y-0.5">
          <h2 className="font-medium">Delete everything</h2>
          <p className="text-sm text-muted-foreground">
            {collection.ontologies_known
              ? `The collection ${collection.label}, all its documents and its ${ontologies}.`
              : 'Unavailable while Oxigraph is unreachable: the collection’s ontologies can’t be checked.'}
          </p>
        </div>
        <ConfirmDialog
          trigger={
            <Button
              variant="destructive"
              className="bg-destructive text-white hover:bg-destructive/90"
              disabled={!collection.ontologies_known}
            >
              <Trash2 />
              Delete everything
            </Button>
          }
          title={`Delete the collection “${collection.label}” and everything built from it?`}
          description={
            <>
              <p>
                All its documents
                {collection.chunk_count !== null ? ` (${plural(collection.chunk_count, 'chunk')})` : ''}
                {ontologyCount > 0
                  ? ` and its ${ontologies}, with their semantic index, Turtle export and domain blueprint,`
                  : ''}{' '}
                are permanently deleted.
              </p>
              <p>To delete only some documents or one ontology, use the sections below instead.</p>
            </>
          }
          confirmText={collection.label}
          confirmLabel="Delete everything"
          onConfirm={async () => {
            await runDeletion(deleteCollection(collection.id), (report) => ({
              title: `${collection.label} deleted.`,
              steps: report.steps,
            }))
            onDeleted()
          }}
        />
      </CardContent>
    </Card>
  )
}
