import createClient, { type Middleware } from 'openapi-fetch'

import type { components, paths } from './schema'

export type Schemas = components['schemas']

/** An error answered by the API: `code` is stable, `message` is safe to show. */
export class ApiError extends Error {
  readonly status: number
  readonly code: string

  constructor(status: number, code: string, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
  }
}

const CSRF_HEADER = 'X-CogMaps-CSRF'

// The session's CSRF token, from /api/me or the sign-in answer. Kept in memory only:
// the session itself is an HttpOnly cookie the page can't read.
let csrfToken: string | null = null
let onUnauthorized: (() => void) | null = null

export function setCsrfToken(token: string | null) {
  csrfToken = token
}

/** Called when a request answers 401: the session ended (expired, signed out elsewhere). */
export function setUnauthorizedHandler(handler: (() => void) | null) {
  onUnauthorized = handler
}

const SAFE_METHODS = new Set(['GET', 'HEAD', 'OPTIONS'])

const sessionMiddleware: Middleware = {
  onRequest({ request }) {
    if (!SAFE_METHODS.has(request.method)) {
      // Before sign-in there is no token yet; the header must still be present.
      request.headers.set(CSRF_HEADER, csrfToken ?? '1')
    }
    return request
  },
  onResponse({ request, response }) {
    const url = new URL(request.url)
    if (response.status === 401 && url.pathname !== '/api/auth/login') {
      onUnauthorized?.()
    }
    return response
  },
}

export const api = createClient<paths>({
  baseUrl: window.location.origin,
  credentials: 'same-origin',
  // Resolved on each call (not captured once), so tests can stub the global fetch.
  fetch: (request) => globalThis.fetch(request),
})
api.use(sessionMiddleware)

/** Turn an openapi-fetch result into its data, or throw an {@link ApiError}. */
export function unwrap<T>(result: { data?: T; error?: unknown; response: Response }): T {
  if (result.error !== undefined || !result.response.ok) {
    throw toApiError(result.response, result.error)
  }
  return result.data as T
}

export function toApiError(response: Response, body: unknown): ApiError {
  const detail = (body as { error?: { code?: string; message?: string } } | undefined)?.error
  if (detail?.code && detail.message) {
    return new ApiError(response.status, detail.code, detail.message)
  }
  return new ApiError(
    response.status,
    'unexpected',
    response.status >= 500
      ? 'The server ran into a problem. Try again in a moment.'
      : `Unexpected answer from the server (${response.status}).`,
  )
}

/** A message to show for any error thrown by a query or mutation. */
export function errorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message
  if (error instanceof TypeError) return 'The server can’t be reached. Check your connection.'
  return 'Something went wrong.'
}

/**
 * POST a form with upload progress (which `fetch` doesn't report): same session, CSRF
 * header and errors as {@link api}. Resolves with the JSON answer; rejects with an
 * {@link ApiError}, a `TypeError` when the server can't be reached, or an `AbortError`.
 */
export function postFormWithProgress<T>(
  path: string,
  form: FormData,
  { onProgress, signal }: { onProgress?: (sent: number, total: number) => void; signal?: AbortSignal } = {},
): Promise<T> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest()
    request.open('POST', path)
    request.withCredentials = true
    request.setRequestHeader(CSRF_HEADER, csrfToken ?? '1')
    request.responseType = 'json'
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress?.(event.loaded, event.total)
    }
    request.onload = () => {
      const response = new Response(null, { status: request.status })
      if (request.status >= 200 && request.status < 300) resolve(request.response as T)
      else {
        if (request.status === 401) onUnauthorized?.()
        reject(toApiError(response, request.response))
      }
    }
    request.onerror = () => reject(new TypeError('Network error'))
    request.onabort = () => reject(new DOMException('The upload was cancelled.', 'AbortError'))
    signal?.addEventListener('abort', () => request.abort(), { once: true })
    request.send(form)
  })
}
