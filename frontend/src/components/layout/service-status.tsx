import { useServiceStatus } from '@/api/queries'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { cn } from '@/lib/utils'

function StatusDot({ label, up, hint }: { label: string; up: boolean | undefined; hint: string }) {
  const state = up === undefined ? 'checking' : up ? 'online' : 'offline'
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span
          className="inline-flex items-center gap-1.5 rounded-full border bg-card px-2.5 py-1 font-mono text-[0.65rem] uppercase tracking-wider text-muted-foreground"
          aria-label={`${label}: ${state}`}
          tabIndex={0}
        >
          <span
            aria-hidden
            className={cn(
              'size-1.5 rounded-full',
              state === 'online' && 'bg-success',
              state === 'offline' && 'bg-destructive',
              state === 'checking' && 'animate-pulse bg-muted-foreground',
            )}
          />
          {label}
        </span>
      </TooltipTrigger>
      <TooltipContent>{state === 'offline' ? hint : `${label} is ${state}.`}</TooltipContent>
    </Tooltip>
  )
}

/** Whether the backends answer: Qdrant (the corpus) and Oxigraph (the ontologies). */
export function ServiceStatusIndicators() {
  const { data } = useServiceStatus()
  return (
    <div className="hidden items-center gap-2 sm:flex">
      <StatusDot label="Qdrant" up={data?.qdrant} hint="Qdrant is offline: the corpus can't be read." />
      <StatusDot
        label="Oxigraph"
        up={data?.oxigraph}
        hint="Oxigraph is offline: ontologies can't be read or built."
      />
    </div>
  )
}
