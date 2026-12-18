import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { readEvents } from '@/api/ask'
import { setCsrfToken } from '@/api/client'
import { linkCitations } from '@/pages/ask/citations'

import { eventsResponse, eventStream, renderApp, settings, signedInApi } from './utils'

// The page loads on first visit: compiling it (and Markdown) once here keeps it out of each test's time.
beforeAll(() => import('@/pages/ask/ask-page'), 60_000)

afterEach(() => {
  vi.unstubAllGlobals()
  setCsrfToken(null)
})

const collections = [
  { id: 'public_handbook', label: 'handbook', is_public: true, can_modify: false },
  { id: 'alice_notes', label: 'notes', is_public: false, can_modify: true },
]

const context = {
  id: 'q1',
  question: 'What is humility?',
  collection: 'alice_notes',
  references: [
    {
      number: 1,
      filename: 'a.pdf',
      chunk_number: 3,
      text: 'Humility is knowing what you do not know.',
      found_by: ['similarity'],
      methods: [],
      score: 0.82,
      in_context: true,
    },
    {
      number: 2,
      filename: 'c.pdf',
      chunk_number: 1,
      text: 'A diverse view.',
      found_by: ['graph'],
      methods: ['supported_diversity'],
      score: null,
      in_context: false,
    },
  ],
}

const pieces = ['Humility means ', '**knowing your limits** ', '[Chunk 1].']
const answerEvents = [
  ...pieces.map((text) => ({ type: 'delta', text })),
  { type: 'done', id: 'q1', model: 'glm-5.3', answer: pieces.join('') },
]

const call = {
  timestamp: '2026-12-17T10:00:00',
  model: 'glm-5.3',
  input_tokens: 900,
  cached_tokens: 0,
  output_tokens: 120,
  latency_s: 2.5,
  energy_kwh: 0.0004,
  gwp_kgco2eq: 0.00002,
  adpe_kgsbeq: null,
  pe_mj: 0.002,
  wcf_l: 0.0005,
}

function askApi(extra = {}) {
  let answered = false
  return signedInApi({
    'GET /api/collections': [200, collections],
    'POST /api/ask': [200, context],
    'POST /api/ask/q1/answer': () => {
      answered = true
      return eventsResponse(...answerEvents)
    },
    'GET /api/llm-calls': () => [200, answered ? [call] : []],
    ...extra,
  })
}

describe('citations', () => {
  it('turns every cited chunk number into a link', () => {
    expect(linkCitations('A [Chunk 1]. B [Chunk 2, Chunk 3]. C [Chunks 4 and 5].')).toBe(
      'A [1](#cite-1). B [2](#cite-2), [3](#cite-3). C [4](#cite-4) and [5](#cite-5).',
    )
    expect(linkCitations('No citation [here].')).toBe('No citation [here].')
  })
})

describe('server-sent events', () => {
  it('reads events however the stream is cut, and skips keep-alives', async () => {
    const stream = eventStream()
    const batches: unknown[][] = []
    const reading = readEvents(stream.response().body!, (events) => batches.push(events))
    stream.sendRaw(': ping\r\n\r\ndata: {"type":"delta",')
    stream.sendRaw('"text":"a"}\n\ndata: {"type":"delta","text":"b"}\n\ndata: {"type":"de')
    stream.sendRaw('lta","text":"c"}\n\n')
    stream.close()
    await reading
    expect(batches).toEqual([
      [
        { type: 'delta', text: 'a' },
        { type: 'delta', text: 'b' },
      ],
      [{ type: 'delta', text: 'c' }],
    ])
  })
})

describe('ask', () => {
  it('asks the chosen collection, then shows the answer, its references and its impact', async () => {
    const requests = askApi()
    renderApp('/ask')
    const user = userEvent.setup()
    await user.type(await screen.findByLabelText('Your question'), 'What is humility?')
    await user.keyboard('{Enter}')

    const exchange = await screen.findByRole('region', { name: 'Question: What is humility?' })
    expect(await within(exchange).findByText('knowing your limits')).toBeInTheDocument()
    expect(within(exchange).getByRole('button', { name: 'Reference 1' })).toBeInTheDocument()
    expect(within(exchange).getByRole('article', { name: 'Reference 1' })).toHaveTextContent(
      'Similarity 0.82',
    )
    const second = within(exchange).getByRole('article', { name: 'Reference 2' })
    expect(second).toHaveTextContent('Supported diversity')
    expect(second).toHaveTextContent('Not read by the model')

    const asked = requests.find((r) => r.method === 'POST' && r.path === '/api/ask')!
    // Their own collection first, not the public one.
    expect(asked.body).toEqual({
      collection: 'alice_notes',
      question: 'What is humility?',
      num_similar: 5,
      num_graph: 5,
    })
    expect(await screen.findByRole('table', { name: 'Language model requests' })).toBeInTheDocument()
    // In the totals and in the requests table.
    expect(screen.getAllByText('0.4 Wh')).toHaveLength(2)
    // The question box is ready for the next one.
    expect(screen.getByLabelText('Your question')).toHaveValue('')
  })

  it('reports a failed answer and asks again on request', async () => {
    let attempts = 0
    askApi({
      'POST /api/ask/q1/answer': () => {
        attempts += 1
        return attempts === 1
          ? eventsResponse(
              { type: 'delta', text: 'Humility is half' },
              {
                type: 'error',
                error: { code: 'llm_failed', message: 'The language model could not answer: timeout' },
              },
            )
          : eventsResponse(...answerEvents)
      },
    })
    renderApp('/ask?collection=public_handbook')
    const user = userEvent.setup()
    await user.type(await screen.findByLabelText('Your question'), 'What is humility?')
    await user.click(screen.getByRole('button', { name: 'Ask' }))
    expect(await screen.findByText('The language model could not answer: timeout')).toBeInTheDocument()
    // What was written before it failed is not kept.
    expect(screen.queryByText(/Humility is half/)).not.toBeInTheDocument()
    // The references are there all the same.
    expect(screen.getByRole('article', { name: 'Reference 1' })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText('knowing your limits')).toBeInTheDocument()
  })

  it('shows the answer as it is written', async () => {
    const stream = eventStream()
    askApi({ 'POST /api/ask/q1/answer': () => stream.response() })
    renderApp('/ask')
    const user = userEvent.setup()
    await user.type(await screen.findByLabelText('Your question'), 'What is humility?')
    await user.keyboard('{Enter}')
    const exchange = await screen.findByRole('region', { name: 'Question: What is humility?' })
    expect(await within(exchange).findByText(/Writing the answer from 2 references/)).toBeInTheDocument()

    stream.send({ type: 'delta', text: pieces[0] }, { type: 'delta', text: pieces[1] })
    expect(await within(exchange).findByText('knowing your limits')).toBeInTheDocument()
    expect(within(exchange).getByText('Writing…')).toBeInTheDocument()
    expect(within(exchange).queryByRole('button', { name: /Copy answer/ })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Ask$/ })).toBeDisabled()

    stream.send({ type: 'delta', text: pieces[2] }, answerEvents.at(-1))
    stream.close()
    expect(await within(exchange).findByRole('button', { name: /Copy answer/ })).toBeInTheDocument()
    expect(within(exchange).getByRole('button', { name: 'Reference 1' })).toBeInTheDocument()
    expect(within(exchange).queryByText('Writing…')).not.toBeInTheDocument()
    expect(within(exchange).getByText('glm-5.3')).toBeInTheDocument()
  })

  it('says when no language model can answer, and does not ask', async () => {
    const requests = askApi({ 'GET /api/settings': [200, { ...settings, llm_ready: false }] })
    renderApp('/ask')
    expect(await screen.findByText(/No language model is available to answer/)).toBeInTheDocument()
    const user = userEvent.setup()
    await user.type(screen.getByLabelText('Your question'), 'Why?')
    expect(screen.getByRole('button', { name: 'Ask' })).toBeDisabled()
    await user.keyboard('{Enter}')
    await waitFor(() => expect(requests.some((r) => r.path === '/api/ask')).toBe(false))
  })
})
