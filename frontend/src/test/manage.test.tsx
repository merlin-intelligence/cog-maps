import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setCsrfToken } from '@/api/client'

import { alice, renderApp, signedInApi } from './utils'

afterEach(() => {
  vi.unstubAllGlobals()
  setCsrfToken(null)
})

const collections = [
  { id: 'public_handbook', label: 'handbook', is_public: true, can_modify: false },
  { id: 'alice_notes', label: 'notes', is_public: false, can_modify: true },
]

const notes = {
  ...collections[1],
  chunk_count: 10,
  ontologies_known: true,
  ontologies: [
    { id: 'alice_notes', name: '' },
    { id: 'alice_notes__draft', name: 'draft' },
  ],
}

const handbook = { ...collections[0], chunk_count: 5, ontologies_known: true, ontologies: [] }

const documents = [
  {
    filename: 'a.pdf',
    chunks: 4,
    days: [
      { date: '2026-10-08', chunks: 3 },
      { date: '2026-12-01', chunks: 1 },
    ],
  },
  { filename: 'dir/b.md', chunks: 2, days: [{ date: '2026-12-01', chunks: 2 }] },
  { filename: 'c.txt', chunks: 4, days: [{ date: '2026-10-08', chunks: 4 }] },
]

function manageApi(extra = {}) {
  return signedInApi({
    'GET /api/collections': [200, collections],
    'GET /api/collections/alice_notes': [200, notes],
    'GET /api/collections/public_handbook': [200, handbook],
    'GET /api/collections/alice_notes/documents': [200, documents],
    'GET /api/collections/public_handbook/documents': [200, []],
    ...extra,
  })
}

function rowsOf(table: HTMLElement) {
  return (
    within(table)
      .getAllByRole('row')
      .slice(1)
      // The filename only: on small screens the first cell also holds the dates.
      .map((row) => within(row).getAllByRole('cell')[0]!.querySelector('.font-mono')?.textContent)
  )
}

describe('manage', () => {
  it('opens on the first own collection and lists all its documents by name', async () => {
    manageApi()
    const { router } = renderApp('/manage')
    const table = await screen.findByRole('table', { name: 'Documents' })
    expect(rowsOf(table)).toEqual(['a.pdf', 'c.txt', 'dir/b.md'])
    expect(screen.getByText('3 documents · 10 chunks.')).toBeInTheDocument()
    await waitFor(() => expect(router.state.location.search).toContain('collection=alice_notes'))
  })

  it('filters documents by ingestion day, from the URL', async () => {
    manageApi()
    renderApp('/manage?collection=alice_notes&date=2026-12-01')
    const table = await screen.findByRole('table', { name: 'Documents added on Tuesday 1 December 2026' })
    expect(rowsOf(table)).toEqual(['a.pdf', 'dir/b.md'])
    // Chunks of that day only.
    expect(screen.getByText('2 documents · 3 chunks added on Tuesday 1 December 2026.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Delete everything added on 1 Dec 2026' })).toBeInTheDocument()
  })

  it('deletes a whole document after confirmation, with its encoded name and the CSRF token', async () => {
    const requests = manageApi({
      'DELETE /api/collections/alice_notes/documents/a.pdf': [200, { documents: 1, chunks: 4 }],
    })
    renderApp('/manage?collection=alice_notes')
    const user = userEvent.setup()
    await user.click(await screen.findByRole('button', { name: 'Delete a.pdf' }))
    const dialog = await screen.findByRole('alertdialog')
    expect(within(dialog).getByText(/and its 4 chunks will be removed/)).toBeInTheDocument()
    await user.click(within(dialog).getByRole('button', { name: 'Delete document' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument())
    const deletion = requests.find((r) => r.method === 'DELETE')!
    expect(deletion.path).toBe('/api/collections/alice_notes/documents/a.pdf')
    expect(deletion.headers.get('X-CogMaps-CSRF')).toBe(alice.csrf_token)
  })

  it('with a day selected, deletes only what of a document was added that day', async () => {
    const requests = manageApi({
      'DELETE /api/collections/alice_notes/documents/a.pdf': [200, { documents: 1, chunks: 1 }],
      'DELETE /api/collections/alice_notes/documents/dir%2Fb.md': [200, { documents: 1, chunks: 2 }],
    })
    renderApp('/manage?collection=alice_notes&date=2026-12-01')
    const user = userEvent.setup()
    await user.click(await screen.findByRole('button', { name: 'Delete a.pdf' }))
    let dialog = await screen.findByRole('alertdialog')
    expect(within(dialog).getByText(/The 3 chunks added on other days are kept/)).toBeInTheDocument()
    await user.click(within(dialog).getByRole('button', { name: 'Delete document' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument())

    // Added on that day only: the whole document goes.
    await user.click(screen.getByRole('button', { name: 'Delete dir/b.md' }))
    dialog = await screen.findByRole('alertdialog')
    await user.click(within(dialog).getByRole('button', { name: 'Delete document' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument())

    const deletions = requests.filter((r) => r.method === 'DELETE')
    expect(deletions.map((r) => r.path)).toEqual([
      '/api/collections/alice_notes/documents/a.pdf',
      '/api/collections/alice_notes/documents/dir%2Fb.md',
    ])
    const fetchMock = vi.mocked(globalThis.fetch)
    const urls = fetchMock.mock.calls
      .map(([input]) => (input as Request).url)
      .filter((u) => u.includes('/documents/'))
    expect(urls[0]).toContain('date=2026-12-01')
    expect(urls[1]).not.toContain('date=')
  })

  it('keeps the dialog open and reports the error when a deletion is refused', async () => {
    manageApi({
      'DELETE /api/collections/alice_notes/ontologies/alice_notes__draft': [
        409,
        { error: { code: 'busy', message: 'An ontology job is running on this ontology.' } },
      ],
    })
    renderApp('/manage?collection=alice_notes')
    const user = userEvent.setup()
    await user.click(await screen.findByRole('button', { name: 'Delete ontology draft' }))
    const dialog = await screen.findByRole('alertdialog')
    await user.click(within(dialog).getByRole('button', { name: 'Delete ontology' }))
    expect(await screen.findByText('An ontology job is running on this ontology.')).toBeInTheDocument()
    expect(screen.getByRole('alertdialog')).toBeInTheDocument()
  })

  it('deletes everything from the first choice under the picker, once the name is typed', async () => {
    let deleted = false
    const requests = manageApi({
      'GET /api/collections': () => [200, deleted ? [collections[0]] : collections],
      'DELETE /api/collections/alice_notes': () => {
        deleted = true
        return [200, { steps: ['Collection and its vectors deleted.'] }]
      },
    })
    const { router } = renderApp('/manage?collection=alice_notes&date=2026-12-01')
    const user = userEvent.setup()
    await user.click(await screen.findByRole('button', { name: 'Delete everything' }))
    const dialog = await screen.findByRole('alertdialog')
    expect(within(dialog).getByText(/and its 2 ontologies/)).toBeInTheDocument()
    const confirm = within(dialog).getByRole('button', { name: 'Delete everything' })
    expect(confirm).toBeDisabled()
    await user.type(within(dialog).getByLabelText(/to confirm/), 'note')
    expect(confirm).toBeDisabled()
    await user.type(within(dialog).getByLabelText(/to confirm/), 's')
    await user.click(confirm)
    await waitFor(() => expect(router.state.location.search).toBe('?collection=public_handbook'))
    expect(requests.filter((r) => r.method === 'DELETE').map((r) => r.path)).toEqual([
      '/api/collections/alice_notes',
    ])
  })

  it('shows public collections read-only to non-admins', async () => {
    manageApi()
    renderApp('/manage?collection=public_handbook')
    expect(await screen.findByText(/Read-only: only administrators can delete documents/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Delete everything' })).not.toBeInTheDocument()
    // Not an admin: no seed management.
    expect(screen.queryByText('Seed ontologies')).not.toBeInTheDocument()
  })

  it('explains why collections are unavailable when Qdrant is down', async () => {
    manageApi({
      'GET /api/collections': [
        503,
        { error: { code: 'qdrant_unavailable', message: 'Qdrant is unreachable at localhost:6333.' } },
      ],
    })
    renderApp('/manage')
    expect(await screen.findByText('Qdrant is unreachable at localhost:6333.')).toBeInTheDocument()
  })

  it('lets administrators manage seeds', async () => {
    manageApi({
      'GET /api/me': [200, { ...alice, is_admin: true }],
      'GET /api/seeds': [200, [{ id: 'fibo', triples: 1200, indexed_entities: null }]],
    })
    renderApp('/manage')
    const table = await screen.findByRole('table', { name: 'Seed ontologies' })
    expect(within(table).getByText('fibo')).toBeInTheDocument()
    expect(within(table).getByText('1,200')).toBeInTheDocument()
    expect(within(table).getByRole('button', { name: 'Delete seed fibo' })).toBeInTheDocument()
  })

  it('loads a seed from a URL and follows it in the background', async () => {
    const task = {
      id: 'task-1',
      kind: 'load',
      seed_id: 'schema',
      source: 'https://schema.org/schema.ttl',
      status: 'running',
      started_at: '2026-12-18T10:00:00',
      message: '',
    }
    let polls = 0
    const requests = manageApi({
      'GET /api/me': [200, { ...alice, is_admin: true }],
      'GET /api/seeds': [200, [{ id: 'fibo', triples: 1200, indexed_entities: 300 }]],
      'GET /api/seed-tasks': [200, null],
      'POST /api/seeds/url': [202, task],
      'GET /api/seed-tasks/task-1': () => {
        polls += 1
        return polls === 1
          ? [200, task]
          : [200, { ...task, status: 'done', message: 'Loaded 4,000 triples.' }]
      },
    })
    renderApp('/manage')
    const user = userEvent.setup()

    await user.click(await screen.findByRole('button', { name: 'Load a seed' }))
    const dialog = screen.getByRole('dialog')
    await user.click(within(dialog).getByRole('tab', { name: 'URL' }))
    const submit = within(dialog).getByRole('button', { name: 'Load seed' })
    await user.type(within(dialog).getByLabelText('URL'), 'ftp://nope')
    expect(submit).toBeDisabled()
    await user.clear(within(dialog).getByLabelText('URL'))
    await user.type(within(dialog).getByLabelText('URL'), 'https://schema.org/schema.ttl')
    const seedId = within(dialog).getByLabelText('Seed id (optional)')
    await user.type(seedId, 'bad id!')
    expect(seedId).toHaveAttribute('aria-invalid', 'true')
    expect(submit).toBeDisabled()
    await user.clear(seedId)
    await user.type(seedId, 'fibo')
    expect(within(dialog).getByText('Already loaded: loading replaces it.')).toBeInTheDocument()
    await user.clear(seedId)
    await user.type(seedId, 'schema')
    await user.click(submit)

    expect(await screen.findByText(/Loading schema…/)).toBeInTheDocument()
    expect(requests.find((r) => r.path === '/api/seeds/url')?.body).toEqual({
      url: 'https://schema.org/schema.ttl',
      seed_id: 'schema',
      format: null,
    })
    // Nothing else starts while it runs.
    expect(screen.getByRole('button', { name: 'Load a seed' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Reindex seed fibo' })).toBeDisabled()

    expect(await screen.findByText(/Loading schema: done/, {}, { timeout: 6000 })).toBeInTheDocument()
    expect(screen.getByText('Loaded 4,000 triples.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Reindex seed fibo' })).toBeEnabled()
    await user.click(screen.getByRole('button', { name: 'Dismiss' }))
    expect(screen.queryByText(/Loading schema: done/)).not.toBeInTheDocument()
  }, 20_000)

  it('shows a seed task already running after a reload', async () => {
    const task = {
      id: 'task-2',
      kind: 'reindex',
      seed_id: 'fibo',
      source: '',
      status: 'running',
      started_at: '2026-12-18T10:00:00',
      message: '',
    }
    manageApi({
      'GET /api/me': [200, { ...alice, is_admin: true }],
      'GET /api/seeds': [200, [{ id: 'fibo', triples: 1200, indexed_entities: 300 }]],
      'GET /api/seed-tasks': [200, task],
      'GET /api/seed-tasks/task-2': [200, task],
    })
    renderApp('/manage')
    expect(await screen.findByText(/Reindexing fibo…/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Load a seed' })).toBeDisabled()
  })
})
