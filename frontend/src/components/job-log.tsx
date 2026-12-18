import { useEffect, useRef } from 'react'

type LogLine = { id: number; message: string }

/** The job's log, kept scrolled to the latest line unless the reader scrolled up. */
export function JobLog({
  lines,
  open,
  label = 'Processing log',
}: {
  lines: LogLine[]
  open: boolean
  label?: string
}) {
  const box = useRef<HTMLPreElement>(null)
  const pinned = useRef(true)
  useEffect(() => {
    if (open && pinned.current && box.current) box.current.scrollTop = box.current.scrollHeight
  }, [lines, open])
  if (!open) return null
  return (
    <pre
      ref={box}
      tabIndex={0}
      aria-label={label}
      onScroll={(event) => {
        const el = event.currentTarget
        pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24
      }}
      className="max-h-80 overflow-auto rounded-lg border bg-background p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap"
    >
      {lines.length > 0 ? lines.map((line) => line.message).join('\n') : 'No log yet.'}
    </pre>
  )
}
