import { CircleAlert, Compass } from 'lucide-react'
import { Link, isRouteErrorResponse, useRouteError } from 'react-router'

import { EmptyState } from '@/components/empty-state'
import { Button } from '@/components/ui/button'

export function NotFoundPage() {
  return (
    <EmptyState
      icon={Compass}
      title="Page not found"
      action={
        <Button asChild variant="outline">
          <Link to="/">Back to home</Link>
        </Button>
      }
    >
      This address doesn’t match any page of CogMaps.
    </EmptyState>
  )
}

/** Shown when a page fails to render: a contained message instead of a blank screen. */
export function RouteErrorPage() {
  const error = useRouteError()
  if (isRouteErrorResponse(error) && error.status === 404) {
    return (
      <main className="mx-auto flex min-h-svh max-w-lg flex-col justify-center px-4">
        <NotFoundPage />
      </main>
    )
  }
  console.error(error)
  return (
    <main className="mx-auto flex min-h-svh max-w-lg flex-col justify-center px-4">
      <EmptyState
        icon={CircleAlert}
        title="Something went wrong"
        action={<Button onClick={() => window.location.reload()}>Reload the page</Button>}
      >
        This page ran into an unexpected problem. Reloading usually fixes it; if it doesn’t, tell your
        administrator what you were doing.
      </EmptyState>
    </main>
  )
}
