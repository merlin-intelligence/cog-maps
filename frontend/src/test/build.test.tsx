import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { setCsrfToken } from '@/api/client'

import { renderApp, signedInApi } from './utils'

beforeAll(() => import('@/pages/ontology-build/build-page'), 60_000)

afterEach(() => {
  vi.unstubAllGlobals()
  setCsrfToken(null)
})

const collections = [
  { id: 'public_handbook', label: 'handbook', is_public: true, can_modify: false },
  { id: 'alice_notes', label: 'notes', is_public: false, can_modify: true },
]

const ontology = { id: 'alice_notes', name: '', origin: 'build', has_content: true, busy: false }

const context = {
  collection: 'alice_notes',
  documents: ['a.pdf', 'b.pdf'],
  seeds: ['fibo'],
  discovery: { model: 'mistral-small', ready: true },
  ontologies: [ontology],
}

const guidance = { blueprint: null, manual: null, template: 'When analyzing {domain}…' }
const usable = { model: 'glm-5.3', supported: true, ready: true, problem: null }

function job(kind: string, status: string, result: unknown = null) {
  return {
    id: `${kind}-1`,
    kind,
    status,
    model: 'glm-5.3',
    ontology_id: 'alice_notes__contracts',
    options: {},
    progress_current: 0,
    progress_total: 0,
    result,
    created_at: '2026-12-18T10:00:00',
    updated_at: '2026-12-18T10:00:05',
  }
}

const state = {
  ontology,
  domain_mode: 'none',
  seed_ids: ['fibo'],
  backups: ['20261217-093000'],
  jobs: {
    reasoning: {
      ...job('reasoning', 'done', {
        changes: 4,
        dedup_pairs: 2,
        disjoint_added: 1,
        inferences: { materialized: 9 },
        checks: [
          { label: 'Before', consistent: true, unsatisfiable: 1, orphans: 3 },
          { label: 'After', consistent: true, orphans: 0 },
        ],
      }),
      ontology_id: 'alice_notes',
    },
  },
}

const shellRoutes: Parameters<typeof signedInApi>[0] = {
  'GET /api/collections': [200, collections],
  'GET /api/build/collections/alice_notes': [200, context],
  'GET /api/build/collections/alice_notes/guidance': [200, guidance],
  'GET /api/ontology-search/model': [200, usable],
  'GET /api/build/collections/alice_notes/ontologies/alice_notes/llm-calls': [200, []],
}

describe('build ontology', () => {
  it('says so when no collection can be built from', async () => {
    signedInApi({ 'GET /api/collections': [200, [collections[0]]] })
    renderApp('/ontology/build')
    expect(await screen.findByText('No collection to build from')).toBeInTheDocument()
  })

  it('builds a new ontology from the chosen documents and seeds, then follows its job', async () => {
    const user = userEvent.setup()
    const contracts = {
      ...ontology,
      id: 'alice_notes__contracts',
      name: 'contracts',
      has_content: false,
      busy: true,
    }
    let started = false
    const requests = signedInApi({
      ...shellRoutes,
      // Once started, the build's ontology is listed (the server lists those of running jobs too).
      'GET /api/build/collections/alice_notes': () => [
        200,
        started ? { ...context, ontologies: [ontology, contracts] } : context,
      ],
      'POST /api/build/collections/alice_notes/builds': () => {
        started = true
        return [202, job('build', 'pending')]
      },
      'GET /api/build/jobs/build-1': [
        200,
        { job: job('build', 'running'), logs: [{ id: 1, message: 'Reading a.pdf' }] },
      ],
      'GET /api/build/collections/alice_notes/ontologies/alice_notes__contracts': [
        200,
        {
          ...state,
          ontology: contracts,
          backups: [],
          jobs: { build: job('build', 'running') },
        },
      ],
    })
    renderApp('/ontology/build?ontology=%2Bnew')

    const launch = await screen.findByRole('button', { name: 'Launch the build' })
    expect(launch).toBeDisabled()
    await user.type(screen.getByLabelText('Name of the new ontology'), 'Contracts')
    await user.click(screen.getByRole('checkbox', { name: 'b.pdf' }))
    await user.click(screen.getByRole('checkbox', { name: 'fibo' }))
    await user.click(launch)

    const post = requests.find((r) => r.method === 'POST')
    expect(post?.body).toEqual({
      name: 'Contracts',
      documents: ['a.pdf'],
      domain_mode: 'none',
      seed_ids: ['fibo'],
    })
    expect(await screen.findByText('Reading a.pdf', {}, { timeout: 3000 })).toBeInTheDocument()
  })

  it('adds no domain guidance unless asked to, then offers its two kinds', async () => {
    const user = userEvent.setup()
    signedInApi({
      ...shellRoutes,
      'GET /api/build/collections/alice_notes/ontologies/alice_notes': [
        200,
        { ...state, domain_mode: 'llm' },
      ],
    })
    renderApp('/ontology/build')

    const tailor = await screen.findByRole('checkbox', { name: 'Tailor the agent to the domain' })
    expect(tailor).not.toBeChecked()
    expect(screen.queryByRole('tablist', { name: 'Domain description' })).not.toBeInTheDocument()
    await user.click(tailor)
    const kinds = screen.getByRole('tablist', { name: 'Domain description' })
    expect(within(kinds).getByRole('tab', { name: 'Discovered by an LLM' })).toHaveAttribute(
      'aria-selected',
      'true',
    )
    await user.click(within(kinds).getByRole('tab', { name: 'Written by hand' }))
    expect(await screen.findByLabelText('Your guidelines')).toHaveValue('When analyzing {domain}…')
  })

  it('shows the last reasoning run and restores a backup', async () => {
    const user = userEvent.setup()
    const requests = signedInApi({
      ...shellRoutes,
      'GET /api/build/collections/alice_notes/ontologies/alice_notes': [200, state],
      'GET /api/build/jobs/reasoning-1': [200, { job: state.jobs.reasoning, logs: [] }],
      'POST /api/build/collections/alice_notes/ontologies/alice_notes/backups/20261217-093000/restore': [
        204,
        undefined,
      ],
    })
    renderApp('/ontology/build?tab=reasoning')

    const steps = await screen.findByRole('tablist', { name: 'Steps' })
    expect(
      within(steps)
        .getAllByRole('tab')
        .map((t) => t.textContent),
    ).toEqual([
      expect.stringContaining('Build'),
      expect.stringContaining('Reasoning'),
      expect.stringContaining('Merge'),
      expect.stringContaining('Copy & edit'),
    ])
    const checks = await screen.findByRole('table', { name: 'Checks' })
    expect(within(checks).getAllByRole('row')).toHaveLength(3)
    expect(screen.getByText('Inferences written').nextSibling).toHaveTextContent('9')
    expect(screen.getByText(/Seeds \(those of the last build\): fibo/)).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Restore' }))
    await user.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'Restore' }))
    expect(
      await screen.findByText(/Ontology restored to the backup of 2026-12-17 09:30:00/),
    ).toBeInTheDocument()
    expect(requests.some((r) => r.method === 'POST' && r.path.endsWith('/restore'))).toBe(true)
  })

  it('launches the reasoning with the chosen options', async () => {
    const user = userEvent.setup()
    const requests = signedInApi({
      ...shellRoutes,
      'GET /api/build/collections/alice_notes/ontologies/alice_notes': [200, { ...state, jobs: {} }],
      'POST /api/build/collections/alice_notes/ontologies/alice_notes/reasoning': [
        202,
        { ...job('reasoning', 'pending'), ontology_id: 'alice_notes' },
      ],
    })
    renderApp('/ontology/build?tab=reasoning')

    await user.click(await screen.findByRole('checkbox', { name: /Materialise inferences/ }))
    expect(screen.getByRole('checkbox', { name: /Review inferences first/ })).toBeDisabled()
    await user.click(screen.getByRole('button', { name: 'Launch the reasoning' }))
    expect(requests.find((r) => r.method === 'POST')?.body).toEqual({
      max_rounds: 3,
      dedup: true,
      fix_orphans: true,
      enrich_disjointness: true,
      infer: false,
      review_inferences: false,
    })
  })

  it('links to the ontology in Explore ontology, from the page and under a finished job', async () => {
    signedInApi({
      ...shellRoutes,
      'GET /api/build/collections/alice_notes/ontologies/alice_notes': [200, state],
      'GET /api/build/jobs/reasoning-1': [200, { job: state.jobs.reasoning, logs: [] }],
    })
    renderApp('/ontology/build?tab=reasoning')

    await screen.findByRole('table', { name: 'Checks' })
    const links = screen.getAllByRole('link', { name: 'Open in Explore ontology' })
    expect(links).toHaveLength(2)
    for (const link of links)
      expect(link).toHaveAttribute('href', '/ontology/explore?ontology=alice_notes%2Falice_notes&tab=browse')
  })
})

const visible = [
  { collection: 'alice_notes', collection_label: 'notes', is_public: false, id: 'alice_notes', name: '' },
  {
    collection: 'public_handbook',
    collection_label: 'handbook',
    is_public: true,
    id: 'public_handbook',
    name: '',
  },
]

describe('merge and copy & edit', () => {
  it('merges the chosen ontology with another into a new one, as the reference or not', async () => {
    const user = userEvent.setup()
    const requests = signedInApi({
      ...shellRoutes,
      'GET /api/build/collections/alice_notes/ontologies/alice_notes': [200, { ...state, jobs: {} }],
      'GET /api/ontologies': [200, visible],
      'POST /api/build/collections/alice_notes/merges': [
        202,
        { ...job('merge', 'pending'), ontology_id: 'alice_notes__merged' },
      ],
    })
    renderApp('/ontology/build?tab=merge')

    const launch = await screen.findByRole('button', { name: 'Launch the merge' })
    expect(launch).toBeDisabled()
    // Only the other ontologies are offered: this one is chosen at the top.
    expect(screen.getByRole('combobox', { name: 'Ontology to merge it with' })).toHaveTextContent('handbook')
    await user.type(screen.getByLabelText('Name of the new ontology'), 'Merged')
    await user.click(launch)
    expect(requests.find((r) => r.method === 'POST')?.body).toEqual({
      name: 'Merged',
      reference: { collection: 'alice_notes', id: 'alice_notes' },
      other: { collection: 'public_handbook', id: 'public_handbook' },
      min_confidence: 0.7,
    })
  })

  it('copies the chosen ontology to edit the copy by chat', async () => {
    const user = userEvent.setup()
    const requests = signedInApi({
      ...shellRoutes,
      'GET /api/build/collections/alice_notes/ontologies/alice_notes': [200, { ...state, jobs: {} }],
      'POST /api/build/collections/alice_notes/copies': [
        202,
        { ...job('edit', 'pending'), ontology_id: 'alice_notes__reviewed' },
      ],
    })
    renderApp('/ontology/build?tab=edit')

    await user.type(await screen.findByLabelText('Name of the new ontology'), 'Reviewed')
    await user.click(screen.getByRole('button', { name: 'Create the copy' }))
    expect(requests.find((r) => r.method === 'POST')?.body).toEqual({
      name: 'Reviewed',
      source: { collection: 'alice_notes', id: 'alice_notes' },
    })
  })

  const copy = {
    id: 'alice_notes__reviewed',
    name: 'reviewed',
    origin: 'edit',
    has_content: true,
    busy: false,
  }
  const chatPath = '/api/build/collections/alice_notes/ontologies/alice_notes__reviewed/chat'
  const proposed = {
    request: 'Merge Car and Vehicle',
    answer: 'They mean the **same** thing.',
    changes: [
      {
        id: 1,
        description: 'concept merge: Car, Vehicle',
        reason: 'Same definition.',
        status: 'proposed',
        result: '',
      },
      { id: 2, description: 'concept update: Car', reason: 'Clearer.', status: 'proposed', result: '' },
    ],
    tool_log: ['concept_get(Car)'],
    undoable: false,
  }
  const idle = { turns: [], running: null, request: null, log: [], error: null }

  function copyRoutes(chat: unknown) {
    return {
      ...shellRoutes,
      'GET /api/ontologies': [200, visible] as [number, unknown],
      'GET /api/build/collections/alice_notes': [200, { ...context, ontologies: [ontology, copy] }] as [
        number,
        unknown,
      ],
      'GET /api/build/collections/alice_notes/ontologies/alice_notes__reviewed': [
        200,
        {
          ...state,
          ontology: copy,
          backups: [],
          jobs: {
            edit: {
              ...job('edit', 'done'),
              ontology_id: 'alice_notes__reviewed',
              options: { source: 'alice_notes', source_collection: 'alice_notes' },
            },
          },
        },
      ] as [number, unknown],
      'GET /api/build/collections/alice_notes/ontologies/alice_notes__reviewed/llm-calls': [200, []] as [
        number,
        unknown,
      ],
      [`GET ${chatPath}`]: [200, chat] as [number, unknown],
    }
  }

  it('asks the editing agent, then applies the proposals picked', async () => {
    const user = userEvent.setup()
    const requests = signedInApi({
      ...copyRoutes({ ...idle, turns: [proposed] }),
      [`POST ${chatPath}/apply`]: [202, { ...idle, turns: [proposed], running: 'apply' }],
    })
    renderApp('/ontology/build?ontology=alice_notes__reviewed&tab=edit')

    expect(await screen.findByText('notes')).toBeInTheDocument()
    expect(await screen.findByText('same')).toBeInTheDocument()
    await user.click(screen.getByRole('checkbox', { name: /concept update: Car/ }))
    await user.click(screen.getByRole('button', { name: 'Apply 1 change' }))
    expect(requests.find((r) => r.path.endsWith('/apply'))?.body).toEqual({ changes: [1] })
    expect(await screen.findByText('Applying the changes…')).toBeInTheDocument()
  })

  it('sends a request and shows it while the agent works', async () => {
    const user = userEvent.setup()
    const requests = signedInApi({
      ...copyRoutes(idle),
      [`POST ${chatPath}`]: [
        202,
        { ...idle, running: 'ask', request: 'Review the hierarchy', log: ['Starting OLAF…'] },
      ],
    })
    renderApp('/ontology/build?ontology=alice_notes__reviewed&tab=edit')

    await user.type(await screen.findByLabelText('Ask for a review or a change'), 'Review the hierarchy')
    await user.click(screen.getByRole('button', { name: 'Send' }))
    expect(requests.find((r) => r.method === 'POST' && r.path === chatPath)?.body).toEqual({
      request: 'Review the hierarchy',
    })
    expect(await screen.findByText('Review the hierarchy')).toBeInTheDocument()
    expect(screen.getByText(/Starting OLAF/)).toBeInTheDocument()
  })

  it('undoes the last applied changes, once confirmed', async () => {
    const user = userEvent.setup()
    const applied = {
      ...proposed,
      changes: proposed.changes.map((c) => ({ ...c, status: c.id === 1 ? 'applied' : 'discarded' })),
      undoable: true,
    }
    const requests = signedInApi({
      ...copyRoutes({ ...idle, turns: [applied] }),
      [`POST ${chatPath}/undo`]: [202, { ...idle, turns: [applied], running: 'undo' }],
    })
    renderApp('/ontology/build?ontology=alice_notes__reviewed&tab=edit')

    expect(await screen.findByText('Applied')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Undo these changes' }))
    await user.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'Undo' }))
    expect(requests.some((r) => r.path.endsWith('/undo'))).toBe(true)
  })
})
