import { zodResolver } from '@hookform/resolvers/zod'
import { useForm } from 'react-hook-form'
import { Navigate, useLocation } from 'react-router'
import { z } from 'zod'

import { errorMessage } from '@/api/client'
import { useLogin, useMe } from '@/api/queries'
import { Brand } from '@/components/brand'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader } from '@/components/ui/card'
import { Field, FieldError, FieldGroup, FieldLabel } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { Spinner } from '@/components/ui/spinner'

const schema = z.object({
  username: z.string().trim().min(1, 'Enter your username.'),
  password: z.string().min(1, 'Enter your password.'),
})

type LoginForm = z.infer<typeof schema>

/** Where to go after signing in: the page asked for, if it is one of ours. */
function nextPath(search: string): string {
  const next = new URLSearchParams(search).get('next')
  return next && next.startsWith('/') && !next.startsWith('//') ? next : '/'
}

export function LoginPage() {
  const location = useLocation()
  const me = useMe()
  const login = useLogin()
  const form = useForm<LoginForm>({
    resolver: zodResolver(schema),
    defaultValues: { username: '', password: '' },
  })

  if (me.data) return <Navigate to={nextPath(location.search)} replace />

  const onSubmit = form.handleSubmit((values) => {
    login.mutate(values, { onError: () => form.resetField('password') })
  })
  const { errors } = form.formState

  return (
    <main className="flex min-h-svh items-center justify-center bg-background px-4 py-12">
      <div className="w-full max-w-sm space-y-8">
        <Brand size="lg" className="items-center text-center" />
        <Card>
          <CardHeader>
            <h1 className="font-heading text-xl font-bold">Sign in</h1>
            <CardDescription>Use the account your administrator gave you.</CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={onSubmit} noValidate>
              <FieldGroup>
                {login.isError ? (
                  <Alert variant="destructive" role="alert">
                    <AlertDescription>{errorMessage(login.error)}</AlertDescription>
                  </Alert>
                ) : null}
                <Field data-invalid={errors.username ? true : undefined}>
                  <FieldLabel htmlFor="username">Username</FieldLabel>
                  <Input
                    id="username"
                    autoComplete="username"
                    autoFocus
                    aria-invalid={errors.username ? true : undefined}
                    {...form.register('username')}
                  />
                  <FieldError>{errors.username?.message}</FieldError>
                </Field>
                <Field data-invalid={errors.password ? true : undefined}>
                  <FieldLabel htmlFor="password">Password</FieldLabel>
                  <Input
                    id="password"
                    type="password"
                    autoComplete="current-password"
                    aria-invalid={errors.password ? true : undefined}
                    {...form.register('password')}
                  />
                  <FieldError>{errors.password?.message}</FieldError>
                </Field>
                <Button type="submit" size="lg" className="w-full" disabled={login.isPending}>
                  {login.isPending ? <Spinner /> : null}
                  Sign in
                </Button>
              </FieldGroup>
            </form>
          </CardContent>
        </Card>
        <p className="text-center font-mono text-[0.65rem] uppercase tracking-widest text-muted-foreground">
          Merlin Intelligence
        </p>
      </div>
    </main>
  )
}
