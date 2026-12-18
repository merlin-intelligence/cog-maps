import { Globe, Lock } from 'lucide-react'

import type { CollectionSummary } from '@/api/collections'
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

type CollectionPickerProps = {
  collections: CollectionSummary[]
  value: string | undefined
  onChange: (id: string) => void
  id?: string
  disabled?: boolean
}

/** Picks one of the user's collections, their own first, then the public ones. */
export function CollectionPicker({ collections, value, onChange, id, disabled }: CollectionPickerProps) {
  const own = collections.filter((c) => !c.is_public)
  const shared = collections.filter((c) => c.is_public)
  return (
    <Select value={value ?? ''} onValueChange={onChange} disabled={disabled}>
      <SelectTrigger id={id} className="w-full sm:w-72">
        <SelectValue placeholder="Choose a collection" />
      </SelectTrigger>
      <SelectContent position="popper">
        {own.length > 0 ? (
          <SelectGroup>
            <SelectLabel>Your collections</SelectLabel>
            {own.map((c) => (
              <SelectItem key={c.id} value={c.id}>
                <Lock className="text-muted-foreground" aria-hidden />
                {c.label}
              </SelectItem>
            ))}
          </SelectGroup>
        ) : null}
        {own.length > 0 && shared.length > 0 ? <SelectSeparator /> : null}
        {shared.length > 0 ? (
          <SelectGroup>
            <SelectLabel>Public</SelectLabel>
            {shared.map((c) => (
              <SelectItem key={c.id} value={c.id}>
                <Globe className="text-muted-foreground" aria-hidden />
                {c.label}
              </SelectItem>
            ))}
          </SelectGroup>
        ) : null}
      </SelectContent>
    </Select>
  )
}
