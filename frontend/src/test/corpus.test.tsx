import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { setCsrfToken } from '@/api/client'

import { renderApp, signedInApi } from './utils'

beforeAll(() => import('@/pages/corpus/corpus-page'), 60_000)

afterEach(() => {
  vi.unstubAllGlobals()
  setCsrfToken(null)
})

const collections = [
  { id: 'public_handbook', label: 'handbook', is_public: true, can_modify: false },
  { id: 'alice_notes', label: 'notes', is_public: false, can_modify: true },
]

const analysis = {
  collection: 'alice_notes',
  documents_total: 5000,
  analysed: 3,
  missing_vectors: 1,
  types: [
    { type: 'DOCX', count: 1 },
    { type: 'PDF', count: 2 },
  ],
  lengths: { mean: 1200.4, std: 300.5, min: 800, max: 1500 },
  documents: [
    { title: 'Climate report', type: 'pdf', length: 1500, cluster: 0, x: 0.5, y: -0.2 },
    { title: 'Health notes', type: 'docx', length: 1300, cluster: 1, x: -0.4, y: 0.1 },
    { title: 'Scanned page', type: 'pdf', length: 800, cluster: null, x: null, y: null },
  ],
  topics: {
    k: 2,
    silhouette: 0.4123,
    clusters: [
      { index: 0, label: 'climate, finance', terms: ['climate', 'finance'], size: 1 },
      { index: 1, label: 'health, heat', terms: ['health', 'heat'], size: 1 },
    ],
  },
  near_duplicate_threshold: 0.99,
  near_duplicates: [{ a: 'Climate report', b: 'Climate report v2', score: 0.9951 }],
  has_wordcloud: true,
}

function corpusApi(extra = {}) {
  return signedInApi({
    'GET /api/collections': [200, collections],
    'GET /api/collections/alice_notes/analysis': [200, analysis],
    ...extra,
  })
}

describe('analyse corpus', () => {
  it('shows the inventory, sizes, word cloud, topics and near-duplicates of the chosen collection', async () => {
    corpusApi()
    renderApp('/corpus/analyse')
    const user = userEvent.setup()

    expect(await screen.findByText(/covers a random sample of 3/)).toBeInTheDocument()
    expect(screen.getByText(/1 document has no stored embedding/)).toBeInTheDocument()

    const inventory = screen.getByRole('region', { name: 'Inventory' })
    expect(within(inventory).getByRole('list', { name: 'Documents per format' })).toHaveTextContent('PDF2')

    const sizes = screen.getByRole('region', { name: 'Document sizes' })
    expect(sizes).toHaveTextContent('Mean1,200')
    expect(within(sizes).getByRole('img', { name: /longest first/ })).toBeInTheDocument()
    await user.click(within(sizes).getByRole('button', { name: 'Show as table' }))
    expect(within(sizes).getByRole('table', { name: 'Document lengths' })).toHaveTextContent('Scanned page')

    expect(screen.getByRole('img', { name: /Word cloud of the collection/ })).toHaveAttribute(
      'src',
      '/api/collections/alice_notes/analysis/wordcloud',
    )

    const topics = screen.getByRole('region', { name: 'Topics' })
    expect(topics).toHaveTextContent('2 clusters, silhouette score 0.412')
    const second = within(topics).getByRole('button', { name: /#2/ })
    await user.click(second)
    expect(second).toHaveAttribute('aria-pressed', 'true')
    expect(
      within(topics).getByRole('img', { name: /cluster 2 \(health, heat\) highlighted/ }),
    ).toBeInTheDocument()
    await user.click(within(topics).getByRole('button', { name: 'Show the documents of cluster 2' }))
    expect(within(topics).getByText('Health notes')).toBeInTheDocument()

    const duplicates = screen.getByRole('list', { name: 'Near-duplicate pairs' })
    expect(duplicates).toHaveTextContent('Climate report↔Climate report v20.995')
  })

  it('says when a collection is empty', async () => {
    corpusApi({
      'GET /api/collections/alice_notes/analysis': [
        200,
        {
          ...analysis,
          documents_total: 0,
          analysed: 0,
          documents: [],
          types: [],
          topics: null,
          near_duplicates: [],
        },
      ],
    })
    renderApp('/corpus/analyse')
    expect(await screen.findByText('This collection is empty')).toBeInTheDocument()
  })

  it('reports a failed analysis', async () => {
    corpusApi({
      'GET /api/collections/alice_notes/analysis': [
        502,
        { error: { code: 'analysis_failed', message: 'Analysing the collection failed: out of memory' } },
      ],
    })
    renderApp('/corpus/analyse')
    expect(await screen.findByText('Analysing the collection failed: out of memory')).toBeInTheDocument()
  })
})
