import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setCsrfToken } from '@/api/client'

import { alice, mockApi, renderApp, settings, signedInApi } from './utils'

afterEach(() => {
  vi.unstubAllGlobals()
  setCsrfToken(null)
})

describe('authentication', () => {
  it('sends a signed-out visitor to the sign-in page, remembering where they were going', async () => {
    mockApi({
      'GET /api/me': [401, { error: { code: 'not_authenticated', message: 'Sign in to continue.' } }],
    })
    // A page bundled with the app: one loaded on first visit would be compiled first, slowly in tests.
    const { router } = renderApp('/manage?collection=x')
    expect(await screen.findByRole('heading', { name: 'Sign in' })).toBeInTheDocument()
    expect(router.state.location.pathname).toBe('/login')
    expect(router.state.location.search).toBe(`?next=${encodeURIComponent('/manage?collection=x')}`)
  })

  it('signs in with the CSRF header, then opens the page asked for', async () => {
    let signedIn = false
    const requests = mockApi({
      'GET /api/me': () =>
        signedIn ? [200, alice] : [401, { error: { code: 'not_authenticated', message: 'x' } }],
      'POST /api/auth/login': () => {
        signedIn = true
        return [200, alice]
      },
      'GET /api/settings': [200, settings],
      'GET /api/status': [200, { qdrant: true, oxigraph: true }],
    })
    const { router } = renderApp('/login?next=%2Fmanage')
    const user = userEvent.setup()
    await user.type(await screen.findByLabelText('Username'), 'alice')
    await user.type(screen.getByLabelText('Password'), 'pw')
    await user.click(screen.getByRole('button', { name: 'Sign in' }))

    await waitFor(() => expect(router.state.location.pathname).toBe('/manage'))
    const login = requests.find((r) => r.path === '/api/auth/login')!
    expect(login.body).toEqual({ username: 'alice', password: 'pw' })
    expect(login.headers.get('X-CogMaps-CSRF')).toBeTruthy()
  })

  it('shows the server’s message when sign-in fails, and clears the password', async () => {
    mockApi({
      'GET /api/me': [401, { error: { code: 'not_authenticated', message: 'x' } }],
      'POST /api/auth/login': [
        401,
        { error: { code: 'invalid_credentials', message: 'Wrong username or password.' } },
      ],
    })
    renderApp('/login')
    const user = userEvent.setup()
    await user.type(await screen.findByLabelText('Username'), 'alice')
    await user.type(screen.getByLabelText('Password'), 'nope')
    await user.click(screen.getByRole('button', { name: 'Sign in' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('Wrong username or password.')
    expect(screen.getByLabelText('Password')).toHaveValue('')
  })

  it('validates the form before calling the API', async () => {
    const requests = mockApi({ 'GET /api/me': [401, { error: { code: 'not_authenticated', message: 'x' } }] })
    renderApp('/login')
    await userEvent.setup().click(await screen.findByRole('button', { name: 'Sign in' }))
    expect(await screen.findByText('Enter your username.')).toBeInTheDocument()
    expect(screen.getByText('Enter your password.')).toBeInTheDocument()
    expect(requests.some((r) => r.path === '/api/auth/login')).toBe(false)
  })

  it('explains when sign-in is unavailable instead of showing the form', async () => {
    mockApi({
      'GET /api/me': [503, { error: { code: 'no_accounts', message: 'No account is configured.' } }],
    })
    renderApp('/')
    expect(await screen.findByRole('heading', { name: 'Sign-in unavailable' })).toBeInTheDocument()
    expect(screen.getByText('No account is configured.')).toBeInTheDocument()
  })
})

describe('signed-in shell', () => {
  it('shows the navigation and the services status, and the model only where it is used', async () => {
    signedInApi()
    const { router } = renderApp('/')
    expect(await screen.findByRole('heading', { name: 'Welcome, alice' })).toBeInTheDocument()
    const nav = screen.getAllByRole('link', { name: /Build ontology/ })
    expect(nav.length).toBeGreaterThan(0)
    expect(await screen.findByLabelText('Qdrant: online')).toBeInTheDocument()
    expect(screen.getByLabelText('Oxigraph: offline')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /glm-5.3/ })).not.toBeInTheDocument()
    await router.navigate('/ask')
    expect(await screen.findByRole('button', { name: /glm-5.3/ })).toBeInTheDocument()
    await router.navigate('/manage')
    await waitFor(() => expect(screen.queryByRole('button', { name: /glm-5.3/ })).not.toBeInTheDocument())
  })

  it('shows a placeholder for a section not migrated yet, and a 404 for unknown pages', async () => {
    signedInApi()
    const { router } = renderApp('/ontology/build')
    expect(await screen.findByRole('heading', { name: 'Build ontology' })).toBeInTheDocument()
    expect(screen.getByText('Coming to the new interface')).toBeInTheDocument()
    await router.navigate('/nowhere')
    expect(await screen.findByRole('heading', { name: 'Page not found' })).toBeInTheDocument()
  })

  it('sends the session CSRF token on changes, and signs out', async () => {
    const requests = signedInApi({ 'POST /api/auth/logout': [204] })
    const { router } = renderApp('/')
    const user = userEvent.setup()
    await user.click(await screen.findByRole('button', { name: 'Account: alice' }))
    await user.click(await screen.findByRole('menuitem', { name: 'Sign out' }))
    await waitFor(() => expect(router.state.location.pathname).toBe('/login'))
    const logout = requests.find((r) => r.path === '/api/auth/logout')!
    expect(logout.headers.get('X-CogMaps-CSRF')).toBe('csrf-alice')
  })

  it('goes back to sign-in when a request answers 401 (session expired)', async () => {
    let expired = false
    mockApi({
      'GET /api/me': () =>
        expired ? [401, { error: { code: 'not_authenticated', message: 'x' } }] : [200, alice],
      'GET /api/settings': [200, settings],
      'GET /api/status': () => {
        expired = true
        return [401, { error: { code: 'not_authenticated', message: 'x' } }]
      },
    })
    const { router } = renderApp('/manage')
    await waitFor(() => expect(router.state.location.pathname).toBe('/login'))
    expect(router.state.location.search).toBe('?next=%2Fmanage')
  })

  it('changes the model from the settings panel', async () => {
    const requests = signedInApi({
      'PATCH /api/settings': [200, { ...settings, llm_model: 'qwen3.8-27b' }],
    })
    renderApp('/ask')
    const user = userEvent.setup()
    await user.click(await screen.findByRole('button', { name: /glm-5.3/ }))
    const panel = await screen.findByRole('dialog', { name: 'Settings' })
    await user.click(within(panel).getByRole('combobox', { name: 'Model' }))
    await user.click(await screen.findByRole('option', { name: 'qwen3.8-27b' }))
    await waitFor(() => expect(requests.some((r) => r.method === 'PATCH')).toBe(true))
    const patch = requests.find((r) => r.method === 'PATCH')!
    expect(patch.body).toEqual({ llm_model: 'qwen3.8-27b' })
    expect(patch.headers.get('X-CogMaps-CSRF')).toBe('csrf-alice')
  })
})
