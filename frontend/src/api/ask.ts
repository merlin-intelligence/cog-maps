import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback } from 'react'

import { api, ApiError, unwrap, type Schemas } from './client'

export type AskRequest = Schemas['AskRequest']
export type AskContext = Schemas['AskContext']
export type AnswerDone = Schemas['AnswerDone']
export type AnswerEvent = Schemas['AnswerDelta'] | AnswerDone | Schemas['AnswerFailed']
export type Reference = Schemas['Reference']
export type LLMCall = Schemas['LLMCall']

export const askKeys = {
  llmCalls: (page: string) => ['llm-calls', page] as const,
}

/** Finds the references for a question (step 1 of 2). */
export function useAsk() {
  return useMutation({
    mutationFn: async (body: AskRequest) => unwrap(await api.POST('/api/ask', { body })),
  })
}

/**
 * Reads a stream of server-sent events, handing over the events of each piece of the stream
 * together (one render per piece, not per event). Comments (keep-alives) are skipped.
 */
export async function readEvents<T>(body: ReadableStream<Uint8Array>, onEvents: (events: T[]) => void) {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    for (;;) {
      const { value, done } = await reader.read()
      buffer += decoder.decode(value, { stream: !done }).replace(/\r\n?/g, '\n')
      const blocks = buffer.split('\n\n')
      buffer = done ? '' : (blocks.pop() ?? '')
      const events = blocks.flatMap((block) => {
        const data = block
          .split('\n')
          .filter((line) => line.startsWith('data:'))
          .map((line) => line.slice(5).replace(/^ /, ''))
        return data.length ? [JSON.parse(data.join('\n')) as T] : []
      })
      if (events.length) onEvents(events)
      if (done) return
    }
  } finally {
    reader.releaseLock()
  }
}

type StreamAnswerOptions = {
  /** Called with the answer so far, each time it grows. */
  onText: (text: string) => void
  /** Aborting closes the connection, which stops the language model. */
  signal?: AbortSignal
}

/** Has the language model answer a question found with `useAsk` (step 2 of 2), as it writes. */
export async function streamAnswer(questionId: string, { onText, signal }: StreamAnswerOptions) {
  const body = unwrap(
    await api.POST('/api/ask/{question_id}/answer', {
      params: { path: { question_id: questionId } },
      parseAs: 'stream',
      signal,
    }),
  )
  if (!body) throw new ApiError(502, 'unexpected', 'The server sent no answer. Try again.')
  let text = ''
  let result: AnswerDone | undefined
  await readEvents<AnswerEvent>(body, (events) => {
    for (const event of events) {
      if (event.type === 'delta') text += event.text
      else if (event.type === 'done') result = event
      else throw new ApiError(502, event.error.code, event.error.message)
    }
    if (!result) onText(text)
  })
  if (!result) throw new ApiError(502, 'interrupted', 'The answer was cut off. Try again.')
  return result
}

/** {@link streamAnswer}, then the impact footer is refreshed: a request counts even when it fails. */
export function useStreamAnswer() {
  const queryClient = useQueryClient()
  return useCallback(
    async (questionId: string, options: StreamAnswerOptions) => {
      try {
        return await streamAnswer(questionId, options)
      } finally {
        void queryClient.invalidateQueries({ queryKey: askKeys.llmCalls('ask') })
      }
    },
    [queryClient],
  )
}

/** This session's language model requests from `page`, with their impact estimates. */
export function useLlmCalls(page: string) {
  return useQuery({
    queryKey: askKeys.llmCalls(page),
    queryFn: async () => unwrap(await api.GET('/api/llm-calls', { params: { query: { page } } })),
  })
}
