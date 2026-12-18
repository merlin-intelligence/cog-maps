import { zodResolver } from '@hookform/resolvers/zod'
import { useForm } from 'react-hook-form'
import { toast } from 'sonner'
import { z } from 'zod'

import { errorMessage } from '@/api/client'
import { useChangePassword } from '@/api/queries'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Field, FieldError, FieldGroup, FieldLabel } from '@/components/ui/field'
import { Input } from '@/components/ui/input'

const schema = z
  .object({
    current_password: z.string().min(1, 'Enter your current password.'),
    new_password: z.string().min(1, 'Enter a new password.'),
    confirm_password: z.string(),
  })
  .refine((v) => v.new_password === v.confirm_password, {
    path: ['confirm_password'],
    message: 'The passwords don’t match.',
  })

type PasswordForm = z.infer<typeof schema>

const fields: { name: keyof PasswordForm; label: string; autoComplete: string }[] = [
  { name: 'current_password', label: 'Current password', autoComplete: 'current-password' },
  { name: 'new_password', label: 'New password', autoComplete: 'new-password' },
  { name: 'confirm_password', label: 'Confirm new password', autoComplete: 'new-password' },
]

type Props = { open: boolean; onOpenChange: (open: boolean) => void }

export function ChangePasswordDialog({ open, onOpenChange }: Props) {
  const change = useChangePassword()
  const form = useForm<PasswordForm>({
    resolver: zodResolver(schema),
    defaultValues: { current_password: '', new_password: '', confirm_password: '' },
  })

  const close = (next: boolean) => {
    if (!next) {
      form.reset()
      change.reset()
    }
    onOpenChange(next)
  }

  const onSubmit = form.handleSubmit((values) =>
    change.mutate(values, {
      onSuccess: () => {
        toast.success('Password updated. Your other sessions were signed out.')
        close(false)
      },
    }),
  )

  return (
    <Dialog open={open} onOpenChange={close}>
      <DialogContent className="sm:max-w-sm">
        <form onSubmit={onSubmit} noValidate>
          <DialogHeader>
            <DialogTitle>Change password</DialogTitle>
            <DialogDescription>Your other open sessions will be signed out.</DialogDescription>
          </DialogHeader>
          <FieldGroup className="py-5">
            {change.isError ? (
              <Alert variant="destructive" role="alert">
                <AlertDescription>{errorMessage(change.error)}</AlertDescription>
              </Alert>
            ) : null}
            {fields.map(({ name, label, autoComplete }) => {
              const error = form.formState.errors[name]
              return (
                <Field key={name} data-invalid={error ? true : undefined}>
                  <FieldLabel htmlFor={name}>{label}</FieldLabel>
                  <Input
                    id={name}
                    type="password"
                    autoComplete={autoComplete}
                    aria-invalid={error ? true : undefined}
                    {...form.register(name)}
                  />
                  <FieldError>{error?.message}</FieldError>
                </Field>
              )
            })}
          </FieldGroup>
          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => close(false)}>
              Cancel
            </Button>
            <Button type="submit" disabled={change.isPending}>
              Update password
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
