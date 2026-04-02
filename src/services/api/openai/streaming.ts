/**
 * OpenAI SSE streaming parser.
 * Converts OpenAI streaming chunks to Anthropic StreamEvent format.
 */
import { randomUUID } from 'crypto'
import type {
  OpenAIChatCompletionChunk,
  OpenAIToolCallDelta,
} from './types.js'
import {
  mapOpenAIFinishReasonToAnthropic,
  mapOpenAIUsageToAnthropic,
} from './adapter.js'

// ─── Types ───────────────────────────────────────────────────

export interface ToolCallAccumulator {
  id: string
  name: string
  arguments: string
}

// ─── SSE Line Parser (AC-3) ─────────────────────────────────

export function parseSSELine(
  line: string,
): OpenAIChatCompletionChunk | null {
  // Skip empty lines, comments, and non-data prefixes
  if (!line || line.startsWith(':') || !line.startsWith('data: ')) {
    return null
  }

  const data = line.slice(6) // Remove 'data: ' prefix

  // Handle [DONE] signal
  if (data === '[DONE]') {
    return null
  }

  try {
    return JSON.parse(data) as OpenAIChatCompletionChunk
  } catch {
    return null
  }
}

// ─── Tool Call Delta Accumulation (AC-5) ─────────────────────

export function accumulateToolCallDelta(
  accumulators: Map<number, ToolCallAccumulator>,
  delta: OpenAIToolCallDelta,
): void {
  const existing = accumulators.get(delta.index)

  if (!existing) {
    // Initialize new accumulator
    accumulators.set(delta.index, {
      id: delta.id || '',
      name: delta.function?.name || '',
      arguments: delta.function?.arguments || '',
    })
  } else {
    // Accumulate arguments
    if (delta.id) existing.id = delta.id
    if (delta.function?.name) existing.name = delta.function.name
    if (delta.function?.arguments) {
      existing.arguments += delta.function.arguments
    }
  }
}

// ─── Full Streaming Response Parser (AC-3 + AC-5) ───────────

export async function* streamOpenAIResponse(
  response: Response,
  model: string,
): AsyncGenerator<Record<string, unknown>> {
  const reader = response.body!.getReader()
  const decoder = new TextDecoder()

  let buffer = ''
  let messageId = ''
  let contentBlockIndex = 0
  let textStarted = false
  const toolCallAccumulators = new Map<number, ToolCallAccumulator>()
  const fullTextParts: string[] = []
  let finalUsage: { input_tokens: number; output_tokens: number } | undefined
  let finalStopReason = 'end_turn'

  // Helper: wrap streaming events so handleMessageFromStream recognizes them
  function wrapEvent(event: Record<string, unknown>): Record<string, unknown> {
    return { type: 'stream_event', event }
  }

  // Emit message_start
  yield wrapEvent({
    type: 'message_start',
    message: {
      id: '',
      type: 'message',
      role: 'assistant',
      model,
      content: [],
      stop_reason: null,
      usage: { input_tokens: 0, output_tokens: 0 },
    },
  })

  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break

      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() || '' // Keep incomplete last line

      for (const line of lines) {
        const trimmed = line.trim()
        const chunk = parseSSELine(trimmed)
        if (!chunk) continue

        if (!messageId && chunk.id) {
          messageId = chunk.id
        }

        const choice = chunk.choices[0]
        if (!choice) continue

        const delta = choice.delta

        // Handle text content delta
        if (delta.content) {
          if (!textStarted) {
            yield wrapEvent({
              type: 'content_block_start',
              index: contentBlockIndex,
              content_block: { type: 'text', text: '' },
            })
            textStarted = true
          }
          yield wrapEvent({
            type: 'content_block_delta',
            index: contentBlockIndex,
            delta: { type: 'text_delta', text: delta.content },
          })
          fullTextParts.push(delta.content)
        }

        // Handle tool_calls delta
        if (delta.tool_calls) {
          for (const tcDelta of delta.tool_calls) {
            accumulateToolCallDelta(toolCallAccumulators, tcDelta)
          }
        }

        // Handle finish_reason
        if (choice.finish_reason) {
          finalStopReason = mapOpenAIFinishReasonToAnthropic(
            choice.finish_reason,
          )
        }

        // Handle usage in final chunk
        if (chunk.usage) {
          finalUsage = mapOpenAIUsageToAnthropic(chunk.usage)
        }
      }
    }
  } finally {
    reader.releaseLock()
  }

  // Build the partial message base (mimics Anthropic's message_start payload)
  const resolvedUsage = finalUsage || { input_tokens: 0, output_tokens: 0 }
  const partialMessage = {
    id: messageId || randomUUID(),
    container: null,
    model,
    role: 'assistant',
    stop_reason: finalStopReason,
    stop_sequence: '',
    type: 'message',
    usage: {
      input_tokens: resolvedUsage.input_tokens,
      output_tokens: resolvedUsage.output_tokens,
      cache_creation_input_tokens: 0,
      cache_read_input_tokens: 0,
      server_tool_use: { web_search_requests: 0, web_fetch_requests: 0 },
      service_tier: null,
      cache_creation: {
        ephemeral_1h_input_tokens: 0,
        ephemeral_5m_input_tokens: 0,
      },
      inference_geo: null,
      iterations: null,
      speed: null,
    },
    content: [] as unknown[],
    context_management: null,
  }

  // Helper: yield a properly structured AssistantMessage for a content block
  function makeAssistantMessage(contentBlock: unknown): Record<string, unknown> {
    return {
      type: 'assistant',
      uuid: randomUUID(),
      timestamp: new Date().toISOString(),
      message: {
        ...partialMessage,
        content: [contentBlock],
      },
      requestId: undefined,
    }
  }

  // Close text content block if we had text, and yield AssistantMessage
  if (textStarted) {
    yield wrapEvent({
      type: 'content_block_stop',
      index: contentBlockIndex,
    })
    const textBlock = { type: 'text', text: fullTextParts.join('') }
    yield makeAssistantMessage(textBlock)
    contentBlockIndex++
  }

  // Emit accumulated tool_use blocks, each as its own AssistantMessage
  const sortedEntries = [...toolCallAccumulators.entries()].sort(
    (a, b) => a[0] - b[0],
  )
  for (const [, acc] of sortedEntries) {
    let parsedInput: unknown
    try {
      parsedInput = JSON.parse(acc.arguments)
    } catch {
      parsedInput = acc.arguments
    }

    const toolBlock = {
      type: 'tool_use',
      id: acc.id,
      name: acc.name,
      input: parsedInput,
    }

    yield wrapEvent({
      type: 'content_block_start',
      index: contentBlockIndex,
      content_block: {
        type: 'tool_use',
        id: acc.id,
        name: acc.name,
        input: {},
      },
    })
    yield wrapEvent({
      type: 'content_block_delta',
      index: contentBlockIndex,
      delta: {
        type: 'input_json_delta',
        partial_json: acc.arguments,
      },
    })
    yield wrapEvent({
      type: 'content_block_stop',
      index: contentBlockIndex,
    })
    yield makeAssistantMessage(toolBlock)
    contentBlockIndex++
  }

  // Emit message_delta and message_stop
  yield wrapEvent({
    type: 'message_delta',
    delta: { stop_reason: finalStopReason },
    usage: resolvedUsage,
  })

  yield wrapEvent({ type: 'message_stop' })
}
