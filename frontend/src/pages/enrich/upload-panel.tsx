import { FileText, Upload, X } from 'lucide-react'
import { useId, useRef, useState, type DragEvent } from 'react'

import { Button } from '@/components/ui/button'
import { formatNumber, plural } from '@/lib/format'
import { cn } from 'cn'

import { extensionOf, formatBytes, mergeFiles } from './model'

type UploadPanelProps = {
  files: File[]
  onChange: (files: File[]) => void
  extensions: string[]
  maxBytes: number
  disabled?: boolean
}

/** A drop zone and the list of files picked so far, with what can't be sent flagged. */
export function UploadPanel({ files, onChange, extensions, maxBytes, disabled }: UploadPanelProps) {
  const inputId = useId()
  const hintId = useId()
  const input = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const accepted = new Set(extensions)
  const total = files.reduce((sum, file) => sum + file.size, 0)
  const tooLarge = total > maxBytes

  const add = (list: FileList | null) => {
    if (list && list.length > 0) onChange(mergeFiles(files, [...list]))
  }
  const onDrop = (event: DragEvent) => {
    event.preventDefault()
    setDragging(false)
    if (!disabled) add(event.dataTransfer.files)
  }

  return (
    <div className="space-y-4">
      <div
        onDragOver={(event) => {
          event.preventDefault()
          if (!disabled) setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={cn(
          'flex flex-col items-center gap-3 rounded-lg border border-dashed px-6 py-10 text-center transition-colors',
          dragging ? 'border-primary bg-accent/50' : 'bg-background',
          disabled && 'opacity-60',
        )}
      >
        <div className="flex size-10 items-center justify-center rounded-full bg-accent text-accent-foreground">
          <Upload className="size-5" aria-hidden />
        </div>
        <div className="space-y-1">
          <p className="font-medium">Drop files here</p>
          <p id={hintId} className="text-sm text-muted-foreground">
            {extensions.map((e) => e.toUpperCase()).join(', ')} · up to {formatBytes(maxBytes)} in all
          </p>
        </div>
        <input
          ref={input}
          id={inputId}
          type="file"
          multiple
          accept={extensions.map((e) => `.${e}`).join(',')}
          className="sr-only"
          aria-describedby={hintId}
          onChange={(event) => {
            add(event.target.files)
            event.target.value = ''
          }}
          disabled={disabled}
        />
        <Button type="button" variant="outline" onClick={() => input.current?.click()} disabled={disabled}>
          Choose files
        </Button>
      </div>

      {files.length > 0 ? (
        <div className="space-y-2">
          <div className="flex items-center justify-between gap-3 text-sm">
            <p className={cn('text-muted-foreground', tooLarge && 'text-destructive')}>
              {plural(files.length, 'file')} · {formatBytes(total)}
              {tooLarge ? ` — over the ${formatBytes(maxBytes)} limit: upload in several goes` : null}
            </p>
            <Button type="button" variant="ghost" size="sm" onClick={() => onChange([])} disabled={disabled}>
              Clear
            </Button>
          </div>
          <ul className="max-h-72 divide-y overflow-y-auto rounded-lg border" aria-label="Files to upload">
            {files.map((file) => {
              const unsupported = !accepted.has(extensionOf(file.name))
              return (
                <li key={file.name} className="flex items-center gap-3 px-3 py-2 text-sm">
                  <FileText className="size-4 shrink-0 text-muted-foreground" aria-hidden />
                  <span className="min-w-0 flex-1 truncate" title={file.name}>
                    {file.name}
                  </span>
                  {unsupported ? (
                    <span className="shrink-0 text-xs text-destructive">Unsupported format</span>
                  ) : (
                    <span className="shrink-0 font-mono text-xs text-muted-foreground tabular-nums">
                      {formatBytes(file.size)}
                    </span>
                  )}
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon-xs"
                    aria-label={`Remove ${file.name}`}
                    onClick={() => onChange(files.filter((f) => f !== file))}
                    disabled={disabled}
                  >
                    <X />
                  </Button>
                </li>
              )
            })}
          </ul>
        </div>
      ) : null}
      <p className="sr-only" aria-live="polite">
        {files.length > 0 ? `${formatNumber(files.length)} selected` : ''}
      </p>
    </div>
  )
}
