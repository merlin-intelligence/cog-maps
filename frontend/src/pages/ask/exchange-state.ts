import type { AskContext } from '@/api/ask'

/** One question, from the search to the answer. */
export type ExchangeState = {
  key: string
  question: string
  collectionLabel: string
  status: 'searching' | 'answering' | 'done' | 'failed'
  context?: AskContext
  /** The answer so far while it is written (Markdown), then all of it. */
  answer?: string
  /** The model that wrote it, once it is done. */
  model?: string
  error?: string
}

/** The question, its answer and its references as plain text, to download. */
export function exchangeAsText(exchange: ExchangeState): string {
  const rule = '='.repeat(40)
  const parts = [
    `Question: ${exchange.question}\n\n${rule}\nAnswer (${exchange.model ?? 'no model'}):\n${rule}\n\n`,
    `${exchange.answer ?? ''}\n\n${rule}\nReferences:\n${rule}\n\n`,
  ]
  for (const ref of exchange.context?.references ?? []) {
    const how = [...ref.found_by, ...ref.methods].join(', ')
    parts.push(
      `[${ref.number}] ${ref.filename} (chunk ${ref.chunk_number}) — ${how}\n---\n${ref.text}\n---\n\n`,
    )
  }
  return parts.join('')
}
