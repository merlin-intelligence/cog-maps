import { act, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { setCsrfToken } from '@/api/client'

import { renderApp, signedInApi } from './utils'

// jsdom has no canvas: a stand-in records what would be drawn and lets tests click nodes.
type Handler = (params: { nodes: number[] }) => void
const networks: FakeNetwork[] = []
class FakeNetwork {
  data: { nodes: { get: () => { id: number }[] }; edges: { get: () => unknown[] } }
  handlers: Record<string, Handler> = {}
  selected: number[] = []
  destroyed = false
  constructor(_element: HTMLElement, data: FakeNetwork['data']) {
    this.data = data
    networks.push(this)
  }
  once(event: string, handler: () => void) {
    if (event === 'stabilizationIterationsDone') queueMicrotask(handler)
  }
  on(event: string, handler: Handler) {
    this.handlers[event] = handler
  }
  setOptions() {}
  fit() {}
  selectNodes(ids: number[]) {
    this.selected = ids
  }
  unselectAll() {
    this.selected = []
  }
  destroy() {
    this.destroyed = true
  }
}

vi.mock('vis-network/standalone', async () => {
  const { DataSet } = await import('vis-data/esnext')
  return { Network: FakeNetwork, DataSet }
})

beforeAll(() => import('@/pages/graphs/graphs-page'), 60_000)

afterEach(() => {
  vi.unstubAllGlobals()
  setCsrfToken(null)
  networks.length = 0
})

const collections = [
  { id: 'public_handbook', label: 'handbook', is_public: true, can_modify: false },
  { id: 'alice_notes', label: 'notes', is_public: false, can_modify: true },
]

const prompt = {
  id: -1,
  label: 'PROMPT',
  kind: 'prompt',
  text: 'What is humility?',
  color: '#c44a28',
  methods: [],
}
const chunk = (id: number, extra = {}) => ({
  id,
  label: String(id),
  kind: 'chunk',
  text: `Passage ${id} about humility.`,
  color: '#4a7fa8',
  size: 14,
  filename: 'a.pdf',
  chunk_number: id + 10,
  methods: [],
  ...extra,
})

const exploration = {
  id: 'g1',
  collection: 'alice_notes',
  prompt: 'What is humility?',
  graph: {
    nodes: [prompt, chunk(0), chunk(1, { filename: 'b.pdf', color: '#9a6010' })],
    edges: [
      { source: -1, target: 0, weight: null },
      { source: 0, target: 1, weight: 0.93 },
    ],
  },
  methods_graph: {
    nodes: [prompt, chunk(1, { methods: ['semantic_bridge', 'supported_diversity'], color: '#2e6b3a' })],
    edges: [{ source: -1, target: 1, weight: null }],
  },
  eigenvalues: [0, 0, 0.412, 0.6],
  ranked_chunks: [
    {
      rank: 1,
      filename: 'b.pdf',
      chunk_number: 11,
      text: 'Passage 1 about humility.',
      methods: ['semantic_bridge', 'supported_diversity'],
      score: 2,
      themes: ['humility', 'limits'],
    },
  ],
  documents: [
    { filename: 'a.pdf', color: '#4a7fa8' },
    { filename: 'b.pdf', color: '#9a6010' },
  ],
  method_colors: {
    spectral_attention: '#9a6010',
    semantic_bridge: '#2e6b3a',
    supported_diversity: '#4a7fa8',
  },
  files: [
    { kind: 'graph_html', filename: 'What_is_humility.html' },
    { kind: 'analysis_txt', filename: 'analysis_notes.txt' },
  ],
}

function graphsApi(extra = {}) {
  return signedInApi({
    'GET /api/collections': [200, collections],
    'GET /api/collections/alice_notes': [
      200,
      { ...collections[1], chunk_count: 1234, ontologies: [], ontologies_known: true },
    ],
    'POST /api/graphs': [200, exploration],
    ...extra,
  })
}

async function generate() {
  const user = userEvent.setup()
  await user.type(await screen.findByLabelText('What to explore'), 'What is humility?')
  await user.click(screen.getByRole('button', { name: /Generate graph/ }))
  return user
}

describe('explore graphs', () => {
  it('draws the knowledge graph of the chosen collection and shows a clicked passage', async () => {
    const requests = graphsApi()
    renderApp('/graphs')
    expect(await screen.findByText('1,234 passages indexed')).toBeInTheDocument()
    const user = await generate()

    const result = await screen.findByRole('region', { name: 'Graph: What is humility?' })
    expect(requests.find((r) => r.method === 'POST' && r.path === '/api/graphs')!.body).toEqual({
      collection: 'alice_notes',
      prompt: 'What is humility?',
    })
    expect(result).toHaveTextContent('2 passages in the graph, 1 picked by the selection methods.')
    expect(within(result).getByText('a.pdf')).toBeInTheDocument()
    expect(within(result).getByText('Click a node to read its passage.')).toBeInTheDocument()
    expect(await within(result).findByRole('button', { name: /Fit to view/ })).toBeInTheDocument()

    const [network] = networks
    expect(network!.data.nodes.get().map((n) => n.id)).toEqual([-1, 0, 1])
    act(() => network!.handlers.click!({ nodes: [1] }))
    const details = within(result).getByRole('complementary', { name: 'Selected node' })
    expect(details).toHaveTextContent('b.pdf')
    expect(details).toHaveTextContent('chunk 11')
    expect(details).toHaveTextContent('Passage 1 about humility.')
    expect(network!.selected).toEqual([1])

    await user.click(within(result).getByRole('tab', { name: 'Methods graph' }))
    expect(within(result).getByText('Supported diversity')).toBeInTheDocument()
    expect(
      networks
        .at(-1)!
        .data.nodes.get()
        .map((n) => n.id),
    ).toEqual([-1, 1])

    await user.click(within(result).getByRole('tab', { name: 'Eigenvalues' }))
    expect(within(result).getByText(/2 eigenvalues are near zero/)).toBeInTheDocument()
    await user.click(within(result).getByRole('button', { name: 'Show as table' }))
    expect(
      within(result).getByRole('table', { name: 'Eigenvalues of the graph Laplacian' }),
    ).toHaveTextContent('0.412')

    await user.click(within(result).getByRole('tab', { name: /Ranked passages/ }))
    const ranked = within(result).getByRole('article', { name: 'Rank 1' })
    expect(ranked).toHaveTextContent('2/3 methods')
    expect(ranked).toHaveTextContent('Themes: humility, limits')
  })

  it('offers the files to download', async () => {
    graphsApi()
    renderApp('/graphs?collection=alice_notes')
    const user = await generate()
    const result = await screen.findByRole('region', { name: 'Graph: What is humility?' })
    await user.click(within(result).getByRole('button', { name: /Download/ }))
    expect(await screen.findByRole('menuitem', { name: 'Analysis (.txt)' })).toHaveAttribute(
      'href',
      '/api/graphs/g1/files/analysis_txt',
    )
    expect(screen.getByRole('menuitem', { name: 'Knowledge graph (.html)' })).toHaveAttribute(
      'download',
      'What_is_humility.html',
    )
  })

  it('reports a failed exploration', async () => {
    graphsApi({
      'POST /api/graphs': [
        502,
        { error: { code: 'exploration_failed', message: 'Building the graph failed: solver diverged' } },
      ],
    })
    renderApp('/graphs')
    await generate()
    expect(await screen.findByText('Building the graph failed: solver diverged')).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: /Graph:/ })).not.toBeInTheDocument()
  })
})
