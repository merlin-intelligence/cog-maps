import { Waypoints } from 'lucide-react'
import { Link } from 'react-router'

import { Button } from '@/components/ui/button'

import { exploreUrl } from './model'

/** To look at the ontology: its Browse tab in Explore ontology. */
export function ExploreButton({ collection, ontologyId }: { collection: string; ontologyId: string }) {
  return (
    <Button asChild variant="outline">
      <Link to={exploreUrl(collection, ontologyId)}>
        <Waypoints />
        Open in Explore ontology
      </Link>
    </Button>
  )
}
