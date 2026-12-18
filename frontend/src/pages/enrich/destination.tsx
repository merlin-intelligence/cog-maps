import { Globe } from 'lucide-react'
import { useId } from 'react'

import type { CollectionSummary } from '@/api/collections'
import { CollectionPicker } from '@/components/collection-picker'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs'

import { COLLECTION_NAME, existingByName, type Destination } from './model'

type DestinationPickerProps = {
  /** The collections the caller may add to. */
  collections: CollectionSummary[]
  value: Destination
  onChange: (value: Destination) => void
  canCreatePublic: boolean
  disabled?: boolean
}

export function DestinationPicker({
  collections,
  value,
  onChange,
  canCreatePublic,
  disabled,
}: DestinationPickerProps) {
  const pickerId = useId()
  const nameId = useId()
  const hintId = useId()
  const nameInvalid = value.mode === 'new' && value.name !== '' && !COLLECTION_NAME.test(value.name)
  const taken = value.mode === 'new' ? existingByName(collections, value.name, value.public) : undefined

  return (
    <div className="space-y-4">
      <Tabs
        value={value.mode}
        onValueChange={(mode) =>
          onChange(
            mode === 'new'
              ? { mode: 'new', name: '', public: false }
              : {
                  mode: 'existing',
                  collection: collections.find((c) => !c.is_public)?.id ?? collections[0]?.id,
                },
          )
        }
      >
        <TabsList aria-label="Destination">
          <TabsTrigger value="existing" disabled={disabled || collections.length === 0}>
            Existing collection
          </TabsTrigger>
          <TabsTrigger value="new" disabled={disabled}>
            New collection
          </TabsTrigger>
        </TabsList>
      </Tabs>

      {value.mode === 'existing' ? (
        <div className="flex flex-wrap items-center gap-3">
          <Label htmlFor={pickerId} className="text-muted-foreground">
            Add to
          </Label>
          <CollectionPicker
            id={pickerId}
            collections={collections}
            value={value.collection}
            onChange={(collection) => onChange({ mode: 'existing', collection })}
            disabled={disabled}
          />
        </div>
      ) : (
        <div className="space-y-3">
          <div className="space-y-1.5">
            <Label htmlFor={nameId}>Name</Label>
            <Input
              id={nameId}
              value={value.name}
              onChange={(event) => onChange({ ...value, name: event.target.value.trim() })}
              placeholder="e.g. annual-reports"
              maxLength={63}
              autoComplete="off"
              spellCheck={false}
              aria-invalid={nameInvalid}
              aria-describedby={hintId}
              disabled={disabled}
              className="w-full sm:w-72"
            />
            <p
              id={hintId}
              className={nameInvalid ? 'text-sm text-destructive' : 'text-sm text-muted-foreground'}
            >
              {taken
                ? 'You already have a collection with this name: the documents will be added to it.'
                : 'Letters, digits, dots, hyphens and underscores; starting with a letter or a digit.'}
            </p>
          </div>
          {canCreatePublic ? (
            <label className="flex w-fit items-center gap-2 text-sm">
              <input
                type="checkbox"
                className="size-4 accent-primary"
                checked={value.public}
                onChange={(event) => onChange({ ...value, public: event.target.checked })}
                disabled={disabled}
              />
              <Globe className="size-4 text-muted-foreground" aria-hidden />
              Public: visible to every user
            </label>
          ) : null}
        </div>
      )}
    </div>
  )
}
