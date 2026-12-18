import type { ReactNode } from 'react'

import { cn } from 'cn'

type PageSectionProps = {
  title: string
  note?: ReactNode
  /** Controls shown on the right of the title. */
  actions?: ReactNode
  className?: string
  children: ReactNode
}

/** A titled card of a page, named after its title for assistive technologies. */
export function PageSection({ title, note, actions, className, children }: PageSectionProps) {
  return (
    <section aria-label={title} className={cn('space-y-4 rounded-xl border bg-card p-5 sm:p-6', className)}>
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <h2 className="font-heading text-xl font-bold">{title}</h2>
          {note ? <p className="text-sm text-muted-foreground">{note}</p> : null}
        </div>
        {actions}
      </header>
      {children}
    </section>
  )
}
