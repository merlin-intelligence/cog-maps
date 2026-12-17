import { Boxes, Trash2 } from 'lucide-react'

import { useDeleteOntology, type CollectionDetail } from '@/api/collections'
import { ConfirmDialog } from '@/components/confirm-dialog'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { plural } from '@/lib/format'

import { runDeletion } from './deletion-toasts'

/** The ontologies built from the collection, each deletable on its own. */
export function OntologiesPanel({ collection }: { collection: CollectionDetail }) {
  const { mutateAsync: deleteOntology } = useDeleteOntology(collection.id)
  const count = collection.ontologies.length

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-lg">Ontologies</CardTitle>
        <CardDescription>
          {collection.ontologies_known && count > 0 ? `${plural(count, 'ontology', 'ontologies')}. ` : ''}
          Deleting an ontology never touches the documents it was built from.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        {!collection.ontologies_known ? (
          <Alert>
            <AlertDescription>
              Oxigraph is unreachable: this collection's ontologies can't be listed or deleted for now.
            </AlertDescription>
          </Alert>
        ) : count === 0 ? (
          <p className="py-6 text-center text-sm text-muted-foreground">
            No ontology has been built from {collection.label}.
          </p>
        ) : (
          <ul className="divide-y rounded-lg border" aria-label="Ontologies">
            {collection.ontologies.map((ontology) => {
              const label = ontology.name || 'Default ontology'
              return (
                <li key={ontology.id} className="flex items-center justify-between gap-4 px-3 py-2.5">
                  <div className="flex min-w-0 items-center gap-3">
                    <Boxes className="size-4 shrink-0 text-muted-foreground" aria-hidden />
                    <div className="min-w-0">
                      <div className="truncate text-sm font-medium">{label}</div>
                      <div className="truncate font-mono text-xs text-muted-foreground">
                        urn:olaf:{ontology.id}
                      </div>
                    </div>
                  </div>
                  {collection.can_modify ? (
                    <ConfirmDialog
                      trigger={
                        <Button variant="ghost" size="icon-sm" aria-label={`Delete ontology ${label}`}>
                          <Trash2 />
                        </Button>
                      }
                      title={`Delete the ontology “${label}”?`}
                      description={
                        <>
                          <p>
                            Its graph is removed from Oxigraph, with its semantic index, its progress through
                            the chunks, its Turtle export and its build, merge and reasoning runs.
                          </p>
                          <p>
                            The domain blueprint shared by the collection's ontologies is kept, and the
                            documents of <strong className="text-foreground">{collection.label}</strong> are
                            not affected.
                          </p>
                        </>
                      }
                      confirmLabel="Delete ontology"
                      onConfirm={() =>
                        runDeletion(deleteOntology(ontology.id), (report) => ({
                          title: `Ontology “${label}” deleted.`,
                          steps: report.steps,
                        }))
                      }
                    />
                  ) : null}
                </li>
              )
            })}
          </ul>
        )}
        {!collection.can_modify ? (
          <p className="text-sm text-muted-foreground">
            Read-only: only administrators can delete the ontologies of public collections.
          </p>
        ) : null}
      </CardContent>
    </Card>
  )
}
