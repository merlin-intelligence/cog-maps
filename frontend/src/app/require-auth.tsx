import { useQueryClient } from '@tanstack/react-query'
import { ShieldAlert } from 'lucide-react'
import { useEffect, type ReactNode } from 'react'
import { Navigate, useLocation } from 'react-router'
import { toast } from 'sonner'

import { errorMessage, setUnauthorizedHandler } from '@/api/client'
import { queryKeys, useMe } from '@/api/queries'
import { Brand } from '@/components/brand'
import { EmptyState } from '@/components/empty-state'
import { Button } from '@/components/ui/button'
import { Spinner } from '@/components/ui/spinner'

/** Renders its children for a signed-in user; otherwise sends them to the sign-in page. */
export function RequireAuth({ children }: { children: ReactNode }) {
  const me = useMe()
  const location = useLocation()
  const queryClient = useQueryClient()

  // A 401 on any request means the session ended: forget the user, which sends them to sign in.
  useEffect(() => {
    setUnauthorizedHandler(() => {
      if (queryClient.getQueryData(queryKeys.me)) {
        toast.info('Your session ended. Sign in again to continue.')
      }
      queryClient.setQueryData(queryKeys.me, null)
    })
    return () => setUnauthorizedHandler(null)
  }, [queryClient])

  if (me.isPending) {
    return (
      <div className="flex min-h-svh flex-col items-center justify-center gap-6">
        <Brand size="lg" className="items-center text-center" />
        <Spinner className="size-5 text-muted-foreground" />
      </div>
    )
  }

  if (me.isError) {
    return (
      <main className="mx-auto flex min-h-svh max-w-lg flex-col justify-center px-4">
        <EmptyState
          icon={ShieldAlert}
          title="Sign-in unavailable"
          action={<Button onClick={() => void me.refetch()}>Try again</Button>}
        >
          {errorMessage(me.error)}
        </EmptyState>
      </main>
    )
  }

  if (!me.data) {
    const next = location.pathname + location.search
    return <Navigate to={next === '/' ? '/login' : `/login?next=${encodeURIComponent(next)}`} replace />
  }

  return children
}
