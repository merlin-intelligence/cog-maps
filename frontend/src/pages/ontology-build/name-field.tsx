import { useId } from 'react'

import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'

/** The name of the ontology a build, a merge or a copy creates. */
export function NameField({
  value,
  onChange,
  hint = 'The collection’s other ontologies are left as they are.',
}: {
  value: string
  onChange: (value: string) => void
  hint?: string
}) {
  const id = useId()
  return (
    <div className="space-y-1.5">
      <Label htmlFor={id}>Name of the new ontology</Label>
      <Input
        id={id}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="e.g. Contracts"
        maxLength={60}
        className="w-full sm:w-72"
      />
      <p className="text-xs text-muted-foreground">{hint}</p>
    </div>
  )
}
