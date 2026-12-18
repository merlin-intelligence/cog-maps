import { Download, ExternalLink, FileDown } from 'lucide-react'
import { useState } from 'react'

import { explorerUrl, ontologyLabel, turtleUrl, type OntologySummary } from '@/api/ontologies'
import { Button } from '@/components/ui/button'
import { Spinner } from '@/components/ui/spinner'

/**
 * The ontology's interactive explorer (search, 1- and 2-hop focus), a standalone page the
 * server draws. Sandboxed: it runs its own scripts but can't reach the app or its session.
 */
export function BrowsePanel({ ontology }: { ontology: OntologySummary }) {
  const src = explorerUrl(ontology)
  const [loaded, setLoaded] = useState<string | null>(null)

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm text-muted-foreground">
          Classes and individuals, coloured by root class. Search an entity, or click one to focus on its
          neighbours. The graph library loads from the internet.
        </p>
        <div className="flex flex-wrap gap-2">
          <Button asChild variant="outline" size="sm">
            <a
              href={`${src}?download=true`}
              download
              title="The whole interactive view, to open in a browser"
            >
              <FileDown />
              Interactive view (.html)
            </a>
          </Button>
          <Button asChild variant="outline" size="sm">
            <a href={turtleUrl(ontology)} download>
              <Download />
              Turtle
            </a>
          </Button>
          <Button asChild variant="outline" size="sm">
            <a href={src} target="_blank" rel="noreferrer">
              <ExternalLink />
              Open in a new tab
            </a>
          </Button>
        </div>
      </div>
      <div className="relative overflow-hidden rounded-lg border bg-background">
        {loaded !== src ? (
          <div
            className="absolute inset-0 flex items-center justify-center gap-2 text-sm text-muted-foreground"
            role="status"
          >
            <Spinner />
            Drawing the ontology…
          </div>
        ) : null}
        <iframe
          key={src}
          src={src}
          title={`Explorer of the ontology ${ontologyLabel(ontology)}`}
          sandbox="allow-scripts allow-popups allow-downloads"
          className="block h-[75vh] min-h-[28rem] w-full"
          onLoad={() => setLoaded(src)}
        />
      </div>
    </div>
  )
}
