import { useId, useState, type ReactElement, type ReactNode } from 'react'

import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { Field, FieldLabel } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { Spinner } from '@/components/ui/spinner'

type ConfirmDialogProps = {
  /** The button that opens the dialog. */
  trigger: ReactElement
  title: string
  description: ReactNode
  confirmLabel: string
  /** For what can't be undone: the user must type this text to confirm. */
  confirmText?: string
  /** Runs on confirm; the dialog stays open, its buttons disabled, until it settles, and closes on success. */
  onConfirm: () => Promise<unknown>
  destructive?: boolean
}

/** Asks before doing something hard to undo. Closes once `onConfirm` succeeds; stays open if it throws. */
export function ConfirmDialog({
  trigger,
  title,
  description,
  confirmLabel,
  confirmText,
  onConfirm,
  destructive = true,
}: ConfirmDialogProps) {
  const [open, setOpen] = useState(false)
  const [typed, setTyped] = useState('')
  const [pending, setPending] = useState(false)
  const inputId = useId()

  const confirmed = confirmText === undefined || typed.trim() === confirmText

  const changeOpen = (next: boolean) => {
    if (pending) return
    setOpen(next)
    if (!next) setTyped('')
  }

  const confirm = async () => {
    setPending(true)
    try {
      await onConfirm()
      setOpen(false)
      setTyped('')
    } catch {
      // The caller reports the error (a toast); the dialog stays open to retry or cancel.
    } finally {
      setPending(false)
    }
  }

  return (
    <AlertDialog open={open} onOpenChange={changeOpen}>
      <AlertDialogTrigger asChild>{trigger}</AlertDialogTrigger>
      <AlertDialogContent className="data-[size=default]:sm:max-w-md">
        <AlertDialogHeader>
          <AlertDialogTitle>{title}</AlertDialogTitle>
          <AlertDialogDescription asChild>
            <div className="w-full space-y-2">{description}</div>
          </AlertDialogDescription>
        </AlertDialogHeader>
        {confirmText !== undefined ? (
          <Field>
            <FieldLabel htmlFor={inputId} className="font-normal">
              <span>
                Type <strong className="font-mono font-medium break-all">{confirmText}</strong> to confirm
              </span>
            </FieldLabel>
            <Input
              id={inputId}
              value={typed}
              onChange={(event) => setTyped(event.target.value)}
              autoComplete="off"
              spellCheck={false}
              disabled={pending}
            />
          </Field>
        ) : null}
        <AlertDialogFooter>
          <AlertDialogCancel disabled={pending}>Cancel</AlertDialogCancel>
          <Button
            variant={destructive ? 'destructive' : 'default'}
            // Solid: the one red button of the dialog, unlike the subtle destructive buttons of the page.
            className={destructive ? 'bg-destructive text-white hover:bg-destructive/90' : undefined}
            disabled={!confirmed || pending}
            onClick={() => void confirm()}
          >
            {pending ? <Spinner /> : null}
            {confirmLabel}
          </Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
