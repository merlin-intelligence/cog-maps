import { AlertTriangle } from 'lucide-react'
import { useState, type FormEvent } from 'react'
import { toast } from 'sonner'

import { errorMessage } from '@/api/client'
import { useSettings, useUpdateSettings, type Settings, type SettingsUpdate } from '@/api/queries'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Field, FieldDescription, FieldGroup, FieldLabel, FieldSet, FieldLegend } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from '@/components/ui/sheet'
import { Skeleton } from '@/components/ui/skeleton'

type SettingsSheetProps = { open: boolean; onOpenChange: (open: boolean) => void }

export function SettingsSheet({ open, onOpenChange }: SettingsSheetProps) {
  const settings = useSettings()
  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent className="w-full overflow-y-auto sm:max-w-md">
        <SheetHeader>
          <SheetTitle>Settings</SheetTitle>
          <SheetDescription>Apply to your session only.</SheetDescription>
        </SheetHeader>
        <div className="px-4 pb-6">
          {settings.data ? (
            <SettingsForm settings={settings.data} />
          ) : settings.isError ? (
            <Alert variant="destructive">
              <AlertDescription>{errorMessage(settings.error)}</AlertDescription>
            </Alert>
          ) : (
            <div className="space-y-4">
              <Skeleton className="h-16" />
              <Skeleton className="h-16" />
              <Skeleton className="h-16" />
            </div>
          )}
        </div>
      </SheetContent>
    </Sheet>
  )
}

function SettingsForm({ settings }: { settings: Settings }) {
  const update = useUpdateSettings()
  const provider = settings.providers.find((p) => p.id === settings.llm_provider)

  const change = (body: SettingsUpdate) =>
    update.mutate(body, { onError: (error) => toast.error(errorMessage(error)) })

  return (
    <FieldGroup>
      <FieldSet>
        <FieldLegend>Language model</FieldLegend>
        <FieldDescription>Used to answer on Ask.</FieldDescription>
        <FieldGroup>
          <Field>
            <FieldLabel htmlFor="llm-provider">Provider</FieldLabel>
            <Select
              value={settings.llm_provider}
              onValueChange={(value) => change({ llm_provider: value })}
              disabled={update.isPending}
            >
              <SelectTrigger id="llm-provider" className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {settings.providers.map((p) => (
                  <SelectItem key={p.id} value={p.id}>
                    {p.label}
                    {p.ready ? null : <span className="text-muted-foreground"> — not available</span>}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
          <Field>
            <FieldLabel htmlFor="llm-model">Model</FieldLabel>
            <Select
              value={settings.llm_model || undefined}
              onValueChange={(value) => change({ llm_model: value })}
              disabled={update.isPending || !provider?.models.length}
            >
              <SelectTrigger id="llm-model" className="w-full">
                <SelectValue placeholder="No model available" />
              </SelectTrigger>
              <SelectContent>
                {provider?.models.map((model) => (
                  <SelectItem key={model} value={model}>
                    {model}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
          {settings.llm_ready ? null : (
            <Alert>
              <AlertTriangle />
              <AlertDescription>{notReadyHint(settings.llm_provider)}</AlertDescription>
            </Alert>
          )}
        </FieldGroup>
      </FieldSet>

      <FieldSet>
        <FieldLegend>Embeddings</FieldLegend>
        <Field>
          <FieldLabel htmlFor="device">Device</FieldLabel>
          <Select
            value={settings.device}
            onValueChange={(value) => change({ device: value })}
            disabled={update.isPending}
          >
            <SelectTrigger id="device" className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {settings.devices.map((device) => (
                <SelectItem key={device} value={device}>
                  {device.toUpperCase()}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <FieldDescription>Where questions and new documents are embedded.</FieldDescription>
        </Field>
      </FieldSet>

      <FieldSet>
        <FieldLegend>Vector database</FieldLegend>
        {settings.qdrant.editable ? (
          <QdrantForm key={`${settings.qdrant.host}:${settings.qdrant.port}`} settings={settings} />
        ) : (
          <p className="font-mono text-sm text-muted-foreground">
            Qdrant · {settings.qdrant.host}:{settings.qdrant.port}
          </p>
        )}
      </FieldSet>
    </FieldGroup>
  )
}

function notReadyHint(provider: string): string {
  switch (provider) {
    case 'ollama':
      return 'The Ollama server doesn’t answer, or has no model installed.'
    case 'mistral':
      return 'MISTRAL_API_KEY isn’t set on the server.'
    default:
      return 'SCALEWAY_API_KEY isn’t set on the server.'
  }
}

function QdrantForm({ settings }: { settings: Settings }) {
  const update = useUpdateSettings()
  const [host, setHost] = useState(settings.qdrant.host)
  const [port, setPort] = useState(String(settings.qdrant.port))
  const changed = host !== settings.qdrant.host || port !== String(settings.qdrant.port)

  const onSubmit = (event: FormEvent) => {
    event.preventDefault()
    update.mutate(
      { qdrant_host: host, qdrant_port: Number(port) },
      {
        onSuccess: () => toast.success('Qdrant endpoint updated.'),
        onError: (error) => toast.error(errorMessage(error)),
      },
    )
  }

  return (
    <form onSubmit={onSubmit} className="space-y-3">
      <div className="grid grid-cols-[1fr_6rem] gap-3">
        <Field>
          <FieldLabel htmlFor="qdrant-host">Host</FieldLabel>
          <Input id="qdrant-host" value={host} onChange={(e) => setHost(e.target.value)} />
        </Field>
        <Field>
          <FieldLabel htmlFor="qdrant-port">Port</FieldLabel>
          <Input
            id="qdrant-port"
            inputMode="numeric"
            value={port}
            onChange={(e) => setPort(e.target.value.replace(/\D/g, ''))}
          />
        </Field>
      </div>
      <FieldDescription>Administrators only.</FieldDescription>
      <Button type="submit" variant="outline" disabled={!changed || !port || update.isPending}>
        Save endpoint
      </Button>
    </form>
  )
}
