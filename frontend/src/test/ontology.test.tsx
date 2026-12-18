import { fireEvent, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { setCsrfToken } from '@/api/client'

import { eventsResponse, eventStream, renderApp, signedInApi } from './utils'

// jsdom has no canvas: a stand-in records what would be drawn.
type Drawn = {
  nodes: { get: () => { id: string; borderWidth: number }[] }
  edges: { get: () => { dashes: unknown }[] }
}
const networks: Drawn[] = []
class FakeNetwork {
  constructor(_element: HTMLElement, data: Drawn) {
    networks.push(data)
  }
  once(event: string, handler: () => void) {
    if (event === 'stabilizationIterationsDone') queueMicrotask(handler)
  }
  setOptions() {}
  fit() {}
  destroy() {}
}

vi.mock('vis-network/standalone', async () => {
  const { DataSet } = await import('vis-data/esnext')
  return { Network: FakeNetwork, DataSet }
})

beforeAll(() => import('@/pages/ontology/explore-page'), 60_000)

afterEach(() => {
  vi.unstubAllGlobals()
  setCsrfToken(null)
  networks.length = 0
})

const ontologies = [
  { collection: 'alice_notes', collection_label: 'notes', is_public: false, id: 'alice_notes', name: '' },
  {
    collection: 'alice_notes',
    collection_label: 'notes',
    is_public: false,
    id: 'alice_notes__draft',
    name: 'draft',
  },
]

const sparqlPath = '/api/ontologies/alice_notes/alice_notes__draft/sparql'
const conversationPath = '/api/ontologies/alice_notes/alice_notes/conversation'

const CAR = 'http://olaf.local/ontology#Car'
const VEHICLE = 'http://olaf.local/ontology#Vehicle'
const CITED = '22222222-2222-2222-2222-222222222222'

function carGraph(withNeighbours: boolean) {
  return {
    nodes: [
      { id: CAR, label: 'Car', kind: 'class', details: ['A road vehicle.'], highlighted: true },
      ...(withNeighbours
        ? [{ id: VEHICLE, label: 'Vehicle', kind: 'class', details: [], highlighted: false }]
        : []),
    ],
    edges: withNeighbours ? [{ source: CAR, target: VEHICLE, label: 'subClassOf', kind: 'subclass' }] : [],
  }
}

const turn = {
  question: 'What is a car?',
  answer: `A **car** is a vehicle [chunk ${CITED}, doc specs.pdf].`,
  model: 'glm-5.3',
  focus: [CAR],
  graph: carGraph(true),
  focus_graph: carGraph(false),
  graph_error: null,
  chunks: [
    { id: CITED, filename: 'specs.pdf', chunk_number: 7, text: 'A car is a vehicle.', cited: true },
    { id: 'read-1', filename: 'cars.pdf', chunk_number: 3, text: 'Cars roll.', cited: false },
  ],
  sparql_queries: [{ query: 'SELECT * WHERE { ?s ?p ?o }', ok: false, result: 'boom' }],
  tool_calls: [{ call: "concept_get(uri='http://olaf.local/ontology#Car')", ok: true }],
}

const usable = { model: 'glm-5.3', supported: true, ready: true, problem: null }

describe('explore ontology', () => {
  it('browses the chosen ontology in a sandboxed explorer', async () => {
    signedInApi({ 'GET /api/ontologies': [200, ontologies] })
    renderApp('/ontology/explore?ontology=alice_notes/alice_notes__draft&tab=browse')

    const frame = await screen.findByTitle(/Explorer of the ontology/)
    expect(frame).toHaveAttribute('src', '/api/ontologies/alice_notes/alice_notes__draft/explorer')
    // Its scripts run, but never with the app's origin.
    expect(frame.getAttribute('sandbox')).not.toContain('allow-same-origin')
    expect(screen.getByRole('link', { name: /Interactive view/ })).toHaveAttribute(
      'href',
      '/api/ontologies/alice_notes/alice_notes__draft/explorer?download=true',
    )
    expect(screen.getByRole('link', { name: 'Turtle' })).toHaveAttribute(
      'href',
      '/api/ontologies/alice_notes/alice_notes__draft/turtle',
    )
    expect(screen.getByText('Drawing the ontology…')).toBeInTheDocument()
    fireEvent.load(frame)
    expect(screen.queryByText('Drawing the ontology…')).not.toBeInTheDocument()
  })

  it('runs SPARQL queries, and says why one is refused', async () => {
    const rows = Array.from({ length: 30 }, (_, i) => ({
      s: { type: 'uri', value: `http://x/${i}` },
      label: { type: 'literal', value: `Thing ${i}`, 'xml:lang': 'en' },
    }))
    const replies = [
      [
        200,
        {
          kind: 'table',
          variables: ['s', 'label'],
          rows,
          boolean: null,
          turtle: '',
          truncated: true,
          max_rows: 30,
        },
      ],
      [
        200,
        {
          kind: 'boolean',
          variables: [],
          rows: [],
          boolean: true,
          turtle: '',
          truncated: false,
          max_rows: 1000,
        },
      ],
      [
        422,
        { error: { code: 'query_refused', message: 'SERVICE (federated queries) is not allowed here.' } },
      ],
    ] as const
    let calls = 0
    const requests = signedInApi({
      'GET /api/ontologies': [200, ontologies],
      [`POST ${sparqlPath}`]: () => replies[calls++] as [number, unknown],
    })
    renderApp('/ontology/explore?ontology=alice_notes/alice_notes__draft&tab=sparql')
    const user = userEvent.setup()

    const editor = await screen.findByLabelText('SPARQL query')
    await user.click(screen.getByRole('button', { name: 'Run query' }))
    const results = await screen.findByRole('region', { name: 'Query results' })
    expect(requests.find((r) => r.path === sparqlPath)?.body).toEqual({
      query: 'SELECT ?s ?p ?o WHERE {\n  ?s ?p ?o\n}\nLIMIT 50',
    })
    expect(within(results).getByText('http://x/0')).toBeInTheDocument()
    expect(within(results).getAllByText('@en').length).toBeGreaterThan(0)
    expect(screen.getByText(/The first 30 rows/)).toBeInTheDocument()

    // Ctrl+Enter runs it too.
    await user.clear(editor)
    await user.type(editor, 'ASK {{ ?s ?p ?o }')
    await user.keyboard('{Control>}{Enter}{/Control}')
    expect(await screen.findByText('true')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Run query' }))
    expect(await screen.findByText(/SERVICE \(federated queries\) is not allowed/)).toBeInTheDocument()
  })

  it('asks the ontology, following the agent, and shows what it used', async () => {
    const stream = eventStream()
    let turns: unknown[] = []
    const requests = signedInApi({
      'GET /api/ontologies': [200, ontologies],
      'GET /api/ontology-search/model': [200, usable],
      'GET /api/llm-calls': [200, []],
      [`GET ${conversationPath}`]: () => [200, { turns, running: false }],
      [`POST ${conversationPath}`]: () => stream.response(),
      [`DELETE ${conversationPath}`]: () => {
        turns = []
        return [204]
      },
    })
    renderApp('/ontology/explore')
    const user = userEvent.setup()

    expect(await screen.findByText(/Follow-up questions keep/)).toBeInTheDocument()
    // The model picked in the header: no other choice here.
    expect(screen.queryByRole('combobox', { name: 'Model' })).not.toBeInTheDocument()
    await user.type(screen.getByLabelText('Your question'), 'What is a car?{Enter}')

    expect(await screen.findByText('Starting the agent…')).toBeInTheDocument()
    stream.send({ type: 'log', message: "concept_search(query='car')" })
    const log = await screen.findByRole('list', { name: 'What the agent does' })
    expect(log).toHaveTextContent("concept_search(query='car')")
    expect(screen.getByRole('button', { name: /Ask$/ })).toBeDisabled()
    expect(requests.find((r) => r.method === 'POST')?.body).toEqual({ question: 'What is a car?' })

    turns = [turn]
    stream.send({ type: 'done', turn })
    stream.close()
    // The answer, in Markdown, where the agent's progress was.
    const answer = (await screen.findByText('car', { selector: 'strong' })).closest('article')!
    expect(screen.queryByRole('list', { name: 'What the agent does' })).not.toBeInTheDocument()

    // The ontology behind it: Car, used, and its neighbour Vehicle.
    expect(within(answer).getByText('1 entity used')).toBeInTheDocument()
    expect(
      networks
        .at(-1)!
        .nodes.get()
        .map((n) => [n.id, n.borderWidth]),
    ).toEqual([
      [CAR, 4],
      [VEHICLE, 1],
    ])
    await user.click(within(answer).getByRole('tab', { name: 'Used only' }))
    expect(
      networks
        .at(-1)!
        .nodes.get()
        .map((n) => n.id),
    ).toEqual([CAR])

    // The citation opens the chunk it cites.
    await user.click(within(answer).getByRole('button', { name: 'Chunk 1' }))
    expect(within(answer).getByRole('tab', { name: 'Chunks (2)' })).toHaveAttribute('aria-selected', 'true')
    expect(within(answer).getByText('A car is a vehicle.')).toBeInTheDocument()
    expect(within(answer).getByText('Cited')).toBeInTheDocument()

    await user.click(within(answer).getByRole('tab', { name: 'Trace' }))
    expect(within(answer).getByText('Failed: boom')).toBeInTheDocument()
    expect(within(answer).getByText(/concept_get/)).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'New conversation' }))
    expect(await screen.findByText(/Follow-up questions keep/)).toBeInTheDocument()
    expect(requests.some((r) => r.method === 'DELETE')).toBe(true)
  })

  it('says why a question failed, and keeps it to ask again', async () => {
    signedInApi({
      'GET /api/ontologies': [200, ontologies],
      'GET /api/ontology-search/model': [200, usable],
      'GET /api/llm-calls': [200, []],
      [`GET ${conversationPath}`]: [200, { turns: [], running: false }],
      [`POST ${conversationPath}`]: () =>
        eventsResponse(
          { type: 'log', message: 'Starting OLAF…' },
          {
            type: 'error',
            error: { code: 'search_failed', message: 'The search failed: the model is down' },
          },
        ),
    })
    renderApp('/ontology/explore')
    const user = userEvent.setup()

    const input = await screen.findByLabelText('Your question')
    await user.type(input, 'Why?{Enter}')
    expect(await screen.findByText('The search failed: the model is down')).toBeInTheDocument()
    expect(input).toHaveValue('Why?')
    expect(screen.getByRole('button', { name: 'Ask' })).toBeEnabled()
  })

  it('follows a question still being answered after a reload', async () => {
    let running = true
    signedInApi({
      'GET /api/ontologies': [200, ontologies],
      'GET /api/ontology-search/model': [200, usable],
      'GET /api/llm-calls': [200, []],
      [`GET ${conversationPath}`]: () => [200, running ? { turns: [], running } : { turns: [turn], running }],
    })
    renderApp('/ontology/explore')
    expect(await screen.findByText(/A question is being answered/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Ask$/ })).toBeDisabled()
    running = false
    expect(
      await screen.findByRole('article', { name: 'What is a car?' }, { timeout: 6000 }),
    ).toBeInTheDocument()
  }, 15_000)

  it("says when the header's model can't be used by the agent", async () => {
    const problem = "gpt-oss-120b can't call tools, which the agent needs: pick another model in the header."
    signedInApi({
      'GET /api/ontologies': [200, ontologies],
      'GET /api/ontology-search/model': [
        200,
        { model: 'gpt-oss-120b', supported: false, ready: false, problem },
      ],
      'GET /api/llm-calls': [200, []],
      [`GET ${conversationPath}`]: [200, { turns: [], running: false }],
    })
    renderApp('/ontology/explore')
    const user = userEvent.setup()
    expect(await screen.findByText(problem)).toBeInTheDocument()
    await user.type(screen.getByLabelText('Your question'), 'Hi')
    expect(screen.getByRole('button', { name: 'Ask' })).toBeDisabled()
  })

  it('says when there is no ontology to explore', async () => {
    signedInApi({ 'GET /api/ontologies': [200, []] })
    renderApp('/ontology/explore')
    expect(await screen.findByText('No ontology yet')).toBeInTheDocument()
  })
})
