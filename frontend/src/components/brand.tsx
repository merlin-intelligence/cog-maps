import { cn } from '@/lib/utils'

/** The CogMaps wordmark, with its tagline. */
export function Brand({ className, size = 'md' }: { className?: string; size?: 'md' | 'lg' }) {
  return (
    <div className={cn('flex flex-col', className)}>
      <span
        className={cn(
          'font-heading font-black leading-none tracking-tight',
          size === 'lg' ? 'text-5xl' : 'text-2xl',
        )}
      >
        CogMaps
      </span>
      <span
        className={cn(
          'font-mono uppercase tracking-[0.2em] text-primary',
          size === 'lg' ? 'mt-2 text-xs' : 'mt-1 text-[0.6rem]',
        )}
      >
        accelerate clarity
      </span>
    </div>
  )
}
