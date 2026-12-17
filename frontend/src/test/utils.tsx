import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render } from '@testing-library/react'
import { createMemoryRouter, RouterProvider } from 'react-router'
import { vi } from 'vitest'

import { routes } from '@/app/router'
import { Toaster } from '@/components/ui/sonner'
import { TooltipProvider } from '@/components/ui/tooltip'

type Reply = [status: number, body?: unknown]
/** A reply, or a whole `Response` (a stream, other headers). */
type Handler = Reply | ((request: Request) => Reply | Response | Promise<Reply | Response>)

export type RecordedRequest = { method: string; path: string; headers: Headers; body: unknown }

/**
 * Stub `fetch` with an in-memory API: `{ 'GET /api/me': [200, me] }`.
 * Unlisted routes answer 404. Returns the requests made, for assertions.
 */
export function mockApi(handlers: Record<string, Handler>) {
  const requests: RecordedRequest[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: Request) => {
      const url = new URL(input.url)
      const key = `${input.method} ${url.pathname}`
      const text = await input.clone().text()
      requests.push({
        method: input.method,
        path: url.pathname,
        headers: input.headers,
        body: text ? JSON.parse(text) : undefined,
      })
      const handler = handlers[key]
      const reply: Reply | Response = handler
        ? typeof handler === 'function'
          ? await handler(input)
          : handler
        : [404, { error: { code: 'not_found', message: 'Not found.' } }]
      if (reply instanceof Response) return reply
      const [status, body] = reply
      return new Response(body === undefined ? null : JSON.stringify(body), {
        status,
        headers: { 'Content-Type': 'application/json' },
      })
    }),
  )
  return requests
}

export function renderApp(path = '/') {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  })
  const router = createMemoryRouter(routes, { initialEntries: [path] })
  const result = render(
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <RouterProvider router={router} />
        <Toaster />
      </TooltipProvider>
    </QueryClientProvider>,
  )
  return { ...result, router, queryClient }
}

export const alice = { username: 'alice', is_admin: false, is_guest: false, csrf_token: 'csrf-alice' }

export const settings = {
  llm_provider: 'scaleway',
  llm_model: 'glm-5.3',
  llm_ready: true,
  providers: [
    { id: 'scaleway', label: 'Scaleway', models: ['glm-5.3', 'qwen3.8-27b'], ready: true },
    { id: 'mistral', label: 'Mistral', models: ['mistral-large-4'], ready: false },
    { id: 'ollama', label: 'Ollama', models: [], ready: false },
  ],
  device: 'cpu',
  devices: ['cpu'],
  qdrant: { host: 'localhost', port: 6333, editable: false },
}

/** The API of a signed-in session, with everything the shell loads. */
export function signedInApi(extra: Record<string, Handler> = {}) {
  return mockApi({
    'GET /api/me': [200, alice],
    'GET /api/settings': [200, settings],
    'GET /api/status': [200, { qdrant: true, oxigraph: false }],
    ...extra,
  })
}

/** A stream of server-sent events whose pieces the test sends when it wants. */
export function eventStream() {
  const encoder = new TextEncoder()
  let controller!: ReadableStreamDefaultController<Uint8Array>
  const body = new ReadableStream<Uint8Array>({ start: (c) => void (controller = c) })
  return {
    response: () => new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } }),
    /** Sends raw text: events, parts of events, comments. */
    sendRaw: (text: string) => controller.enqueue(encoder.encode(text)),
    send: (...events: unknown[]) =>
      controller.enqueue(encoder.encode(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(''))),
    close: () => controller.close(),
  }
}

/** A finished stream of server-sent events. */
export function eventsResponse(...events: unknown[]) {
  const stream = eventStream()
  stream.send(...events)
  stream.close()
  return stream.response()
}
