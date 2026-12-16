import { Construction, ExternalLink } from 'lucide-react'

import type { Section } from '@/app/sections'
import { EmptyState } from '@/components/empty-state'
import { PageHeader } from '@/components/page-header'
import { Button } from '@/components/ui/button'

// Where the Streamlit app runs during the migration (build-time setting, optional).
const legacyAppUrl = import.meta.env.VITE_LEGACY_APP_URL as string | undefined

/** A section not migrated yet: it still lives in the previous interface. */
export function SectionPlaceholderPage({ section }: { section: Section }) {
  return (
    <div className="space-y-8">
      <PageHeader title={section.title} description={section.description} />
      <EmptyState
        icon={Construction}
        title="Coming to the new interface"
        action={
          legacyAppUrl ? (
            <Button asChild variant="outline">
              <a href={legacyAppUrl} target="_blank" rel="noreferrer">
                Open the previous interface
                <ExternalLink />
              </a>
            </Button>
          ) : null
        }
      >
        This section is being rebuilt. Until then, it is available in the previous interface.
      </EmptyState>
    </div>
  )
}
