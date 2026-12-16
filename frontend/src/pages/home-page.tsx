import { ArrowRight } from 'lucide-react'
import { Link } from 'react-router'

import { useMe } from '@/api/queries'
import { sectionGroups } from '@/app/sections'
import { PageHeader } from '@/components/page-header'
import { Badge } from '@/components/ui/badge'
import { Card, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'

export function HomePage() {
  const me = useMe()
  const name = me.data && !me.data.is_guest ? `, ${me.data.username}` : ''

  return (
    <div className="space-y-10">
      <PageHeader
        title={`Welcome${name}`}
        description="Turn your documents into a corpus you can question, map and model."
      />
      {sectionGroups.map((group) => (
        <section key={group.label} className="space-y-3">
          <h2 className="font-mono text-xs uppercase tracking-[0.18em] text-muted-foreground">
            {group.label}
          </h2>
          <div className="grid gap-4 sm:grid-cols-2">
            {group.sections.map((section) => (
              <Link
                key={section.path}
                to={section.path}
                className="group rounded-xl outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
              >
                <Card className="h-full transition-colors group-hover:border-primary/40 group-hover:bg-accent/40">
                  <CardHeader>
                    <div className="flex items-start gap-3">
                      <div className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-accent text-accent-foreground">
                        <section.icon className="size-4.5" aria-hidden />
                      </div>
                      <div className="min-w-0 flex-1 space-y-1">
                        <CardTitle className="flex items-center gap-2">
                          {section.title}
                          {section.available ? null : (
                            <Badge variant="outline" className="font-mono text-[0.6rem] uppercase">
                              soon
                            </Badge>
                          )}
                          <ArrowRight
                            className="ml-auto size-4 text-muted-foreground opacity-0 transition-opacity group-hover:opacity-100"
                            aria-hidden
                          />
                        </CardTitle>
                        <CardDescription>{section.description}</CardDescription>
                      </div>
                    </div>
                  </CardHeader>
                </Card>
              </Link>
            ))}
          </div>
        </section>
      ))}
    </div>
  )
}
