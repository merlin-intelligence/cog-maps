import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { setCsrfToken } from '@/api/client'

import { renderApp, signedInApi } from './utils'

beforeAll(() => import('@/pages/enrich/enrich-page'), 60_000)

afterEach(() => {
  vi.unstubAllGlobals()
  setCsrfToken(null)
})

const collections = [
  { id: 'public_handbook', label: 'handbook', is_public: true, can_modify: false },
  { id: 'alice_notes', label: 'notes', is_public: false, can_modify: true },
]

const options = {
  upload_extensions: ['pdf', 'docx', 'xlsx', 'csv', 'pptx', 'txt', 'md'],
  max_upload_mb: 500,
  ocr_available: false,
  can_create_public: false,
  device: 'cpu',
}

function job(status: string, current = 0, total = 0) {
  return {
    id: 'job-1',
    status,
    collection: 'alice_notes',
    collection_label: 'notes',
    is_public: false,
    created_at: '2026-12-17T10:00:00',
    updated_at: '2026-12-17T10:00:05',
    progress_current: current,
    progress_total: total,
  }
}

const idle = { collection: 'alice_notes', latest_job: null, resumable: false }

/** XMLHttpRequest as the upload uses it: answers 202 with the job once "sent". */
class FakeUpload {
  static sent: FormData[] = []
  upload: {
    onprogress: ((event: { lengthComputable: boolean; loaded: number; total: number }) => void) | null
  } = { onprogress: null }
  status = 0
  response: unknown = null
  responseType = ''
  withCredentials = false
  headers: Record<string, string> = {}
  onload: (() => void) | null = null
  onerror: (() => void) | null = null
  onabort: (() => void) | null = null
  open() {}
  setRequestHeader(name: string, value: string) {
    this.headers[name] = value
  }
  abort() {}
  send(form: FormData) {
    FakeUpload.sent.push(form)
    this.upload.onprogress?.({ lengthComputable: true, loaded: 5, total: 10 })
    setTimeout(() => {
      this.status = 202
      this.response = job('pending')
      this.onload?.()
    }, 0)
  }
}

function fileInput(): HTMLInputElement {
  const input = document.querySelector<HTMLInputElement>('input[type="file"][multiple]')
  if (!input) throw new Error('No file input')
  return input
}

describe('enrich corpus', () => {
  it('uploads files into a collection and follows the ingestion until it is done', async () => {
    FakeUpload.sent = []
    vi.stubGlobal('XMLHttpRequest', FakeUpload)
    let polls = 0
    signedInApi({
      'GET /api/collections': [200, collections],
      'GET /api/ingest/options': [200, options],
      'GET /api/ingest/collections/alice_notes': [200, idle],
      'GET /api/ingest/jobs/job-1': () => {
        polls += 1
        return polls === 1
          ? [200, { job: job('running', 1, 2), logs: [{ id: 1, message: 'Reading report.pdf' }] }]
          : [200, { job: job('done', 2, 2), logs: [{ id: 2, message: 'Indexed 2 files' }] }]
      },
    })
    renderApp('/corpus/enrich')
    const user = userEvent.setup({ applyAccept: false })

    // Only the collections the user may change are offered: their own.
    expect(await screen.findByRole('combobox')).toHaveTextContent('notes')
    expect(screen.getByText(/OCR is off on this server/)).toBeInTheDocument()
    // Non-admins can't create public collections.
    await user.click(screen.getByRole('tab', { name: 'New collection' }))
    expect(screen.queryByRole('checkbox', { name: /Public/ })).not.toBeInTheDocument()
    await user.click(screen.getByRole('tab', { name: 'Existing collection' }))

    await user.upload(fileInput(), [
      new File(['%PDF'], 'report.pdf', { type: 'application/pdf' }),
      new File(['MZ'], 'setup.exe'),
    ])
    const list = screen.getByRole('list', { name: 'Files to upload' })
    expect(within(list).getByText('Unsupported format')).toBeInTheDocument()
    const start = screen.getByRole('button', { name: 'Start ingestion' })
    expect(start).toBeDisabled()
    await user.click(screen.getByRole('button', { name: 'Remove setup.exe' }))
    expect(start).toBeEnabled()

    await user.click(start)
    const ingestion = await screen.findByRole('region', { name: 'Ingestion' })
    const form = FakeUpload.sent[0]!
    expect(form.get('collection')).toBe('alice_notes')
    expect((form.getAll('files') as File[]).map((f) => f.name)).toEqual(['report.pdf'])
    expect(screen.queryByRole('list', { name: 'Files to upload' })).not.toBeInTheDocument()

    expect(await within(ingestion).findByText('File 1 of 2')).toBeInTheDocument()
    expect(within(ingestion).getByLabelText('Processing log')).toHaveTextContent('Reading report.pdf')
    // The next poll, 2 s later, finds it done, with the rest of the log.
    expect(
      await within(ingestion).findByText(/indexed and ready to use/, {}, { timeout: 6000 }),
    ).toBeInTheDocument()
    expect(within(ingestion).getByRole('link', { name: /Analyse/ })).toHaveAttribute(
      'href',
      '/corpus/analyse?collection=alice_notes',
    )
    await user.click(within(ingestion).getByRole('button', { name: /Processing log/ }))
    expect(within(ingestion).getByLabelText('Processing log')).toHaveTextContent(
      'Reading report.pdf Indexed 2 files',
    )
  }, 20_000)

  it('picks up an ingestion already running in the collection, and blocks a second one', async () => {
    signedInApi({
      'GET /api/collections': [200, collections],
      'GET /api/ingest/options': [200, options],
      'GET /api/ingest/collections/alice_notes': [
        200,
        { ...idle, latest_job: job('running'), resumable: true },
      ],
      'GET /api/ingest/jobs/job-1': [200, { job: job('running'), logs: [] }],
    })
    renderApp('/corpus/enrich?collection=alice_notes')

    const ingestion = await screen.findByRole('region', { name: 'Ingestion' })
    expect(await within(ingestion).findByText('Listing the files…')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Start ingestion' })).toBeDisabled()
    expect(screen.getByText(/already running in this collection/)).toBeInTheDocument()
    // Nothing to resume while it runs.
    expect(screen.queryByRole('button', { name: 'Resume' })).not.toBeInTheDocument()
  })

  it('lets admins upload into a new public collection, and shows why an ingestion failed', async () => {
    FakeUpload.sent = []
    vi.stubGlobal('XMLHttpRequest', FakeUpload)
    signedInApi({
      'GET /api/collections': [200, collections],
      'GET /api/ingest/options': [200, { ...options, can_create_public: true }],
      'GET /api/ingest/collections/alice_notes': [200, idle],
      'GET /api/ingest/jobs/job-1': [
        200,
        { job: job('failed'), logs: [{ id: 1, message: 'Fatal: no files' }] },
      ],
    })
    renderApp('/corpus/enrich')
    const user = userEvent.setup({ applyAccept: false })

    await user.click(await screen.findByRole('tab', { name: 'New collection' }))
    const name = screen.getByLabelText('Name')
    await user.type(name, '../escape')
    expect(name).toHaveAttribute('aria-invalid', 'true')
    await user.clear(name)
    await user.type(name, 'reports')
    await user.click(screen.getByRole('checkbox', { name: /Public/ }))

    await user.upload(fileInput(), new File(['# Minutes'], 'minutes.md'))
    await user.click(screen.getByRole('button', { name: 'Start ingestion' }))

    const ingestion = await screen.findByRole('region', { name: 'Ingestion' })
    const form = FakeUpload.sent[0]!
    expect([form.get('name'), form.get('public'), form.get('collection')]).toEqual(['reports', 'true', null])
    expect(await within(ingestion).findByText(/The ingestion failed/)).toBeInTheDocument()
    // A failed job's log is open, to say why.
    expect(within(ingestion).getByLabelText('Processing log')).toHaveTextContent('Fatal: no files')
  })

  it('resumes earlier ingestions, and shows why the server refused', async () => {
    const requests = signedInApi({
      'GET /api/collections': [200, collections],
      'GET /api/ingest/options': [200, options],
      'GET /api/ingest/collections/alice_notes': [200, { ...idle, resumable: true }],
      'POST /api/ingest/resume': [
        409,
        { error: { code: 'busy', message: 'An ingestion into this collection is already running.' } },
      ],
    })
    renderApp('/corpus/enrich')
    const user = userEvent.setup()

    await user.click(await screen.findByRole('button', { name: 'Resume' }))
    expect(
      await screen.findByText('An ingestion into this collection is already running.'),
    ).toBeInTheDocument()
    expect(requests.find((r) => r.path === '/api/ingest/resume')?.body).toEqual({ collection: 'alice_notes' })
  })
})
