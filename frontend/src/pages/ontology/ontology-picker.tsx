import { Globe, Lock } from 'lucide-react'

import { ontologyKey, ontologyLabel, type OntologySummary } from '@/api/ontologies'
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectSeparator,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'

/** Picks one of the ontologies of the user's collections, their own first, then the public ones. */
export function OntologyPicker({
  ontologies,
  value,
  onChange,
  id,
}: {
  ontologies: OntologySummary[]
  value: string | undefined
  onChange: (key: string) => void
  id?: string
}) {
  const own = ontologies.filter((o) => !o.is_public)
  const shared = ontologies.filter((o) => o.is_public)
  const item = (o: OntologySummary) => (
    <SelectItem key={ontologyKey(o)} value={ontologyKey(o)}>
      {o.is_public ? (
        <Globe className="text-muted-foreground" aria-hidden />
      ) : (
        <Lock className="text-muted-foreground" aria-hidden />
      )}
      {ontologyLabel(o)}
    </SelectItem>
  )
  return (
    <Select value={value ?? ''} onValueChange={onChange}>
      <SelectTrigger id={id} className="w-full sm:w-96">
        <SelectValue placeholder="Choose an ontology" />
      </SelectTrigger>
      <SelectContent position="popper">
        {own.length > 0 ? (
          <SelectGroup>
            <SelectLabel>Your collections</SelectLabel>
            {own.map(item)}
          </SelectGroup>
        ) : null}
        {own.length > 0 && shared.length > 0 ? <SelectSeparator /> : null}
        {shared.length > 0 ? (
          <SelectGroup>
            <SelectLabel>Public</SelectLabel>
            {shared.map(item)}
          </SelectGroup>
        ) : null}
      </SelectContent>
    </Select>
  )
}
