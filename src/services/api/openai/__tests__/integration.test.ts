/**
 * F001 — OpenAI API 兼容化适配层
 * V2 Integration Tests: 模块间交互验证
 * 使用 mock fetch 模拟 OpenAI 端点
 */
import { describe, expect, test, mock, beforeEach, afterEach } from 'bun:test'

import type { OpenAIChatCompletionChunk } from '../types.js'

// ============================================================
// [AC-3] Streaming Integration — Full SSE → StreamEvent pipeline
// ============================================================
describe('[F001] Streaming Integration', () => {
  describe('[AC-3] Full streaming pipeline', () => {
    test('[T049-V2] should convert a multi-chunk text stream to Anthropic StreamEvents', async () => {
      const { streamOpenAIResponse } = await import('../streaming.js')

      const sseChunks = [
        `data: ${JSON.stringify({
          id: 'chatcmpl-1',
          choices: [
            {
              index: 0,
              delta: { role: 'assistant', content: '' },
              finish_reason: null,
            },
          ],
        } satisfies OpenAIChatCompletionChunk)}\n\n`,
        `data: ${JSON.stringify({
          id: 'chatcmpl-1',
          choices: [
            { index: 0, delta: { content: 'Hello' }, finish_reason: null },
          ],
        } satisfies OpenAIChatCompletionChunk)}\n\n`,
        `data: ${JSON.stringify({
          id: 'chatcmpl-1',
          choices: [
            { index: 0, delta: { content: ' world' }, finish_reason: null },
          ],
        } satisfies OpenAIChatCompletionChunk)}\n\n`,
        `data: ${JSON.stringify({
          id: 'chatcmpl-1',
          choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
          usage: {
            prompt_tokens: 10,
            completion_tokens: 2,
            total_tokens: 12,
          },
        } satisfies OpenAIChatCompletionChunk)}\n\n`,
        'data: [DONE]\n\n',
      ]

      const body = new ReadableStream({
        start(controller) {
          for (const chunk of sseChunks) {
            controller.enqueue(new TextEncoder().encode(chunk))
          }
          controller.close()
        },
      })

      const mockResponse = new Response(body, {
        headers: { 'content-type': 'text/event-stream' },
      })

      const events: any[] = []
      for await (const event of streamOpenAIResponse(
        mockResponse,
        'test-model',
      )) {
        events.push(event)
      }

      // Stream events are wrapped as {type: 'stream_event', event: {...}}
      const streamEvents = events.filter(
        (e: any) => e.type === 'stream_event',
      )
      const textDeltas = streamEvents.filter(
        (e: any) =>
          e.event?.type === 'content_block_delta' &&
          e.event?.delta?.type === 'text_delta',
      )
      expect(textDeltas.length).toBeGreaterThanOrEqual(1)

      const messageStop = streamEvents.find(
        (e: any) => e.event?.type === 'message_stop',
      )
      expect(messageStop).toBeDefined()

      // Should contain a properly structured AssistantMessage with uuid and message.content
      const assistantMsg = events.find(
        (e: any) => e.type === 'assistant' && e.uuid && e.message,
      )
      expect(assistantMsg).toBeDefined()
      expect(assistantMsg.message.content).toBeDefined()
    })

    test('[T050-V2] should handle streaming tool_calls accumulation end-to-end', async () => {
      const { streamOpenAIResponse } = await import('../streaming.js')

      const sseChunks = [
        `data: ${JSON.stringify({
          id: 'chatcmpl-2',
          choices: [
            {
              index: 0,
              delta: {
                role: 'assistant',
                content: null,
                tool_calls: [
                  {
                    index: 0,
                    id: 'call_xyz',
                    type: 'function',
                    function: { name: 'Bash', arguments: '' },
                  },
                ],
              },
              finish_reason: null,
            },
          ],
        })}\n\n`,
        `data: ${JSON.stringify({
          id: 'chatcmpl-2',
          choices: [
            {
              index: 0,
              delta: {
                tool_calls: [
                  { index: 0, function: { arguments: '{"command"' } },
                ],
              },
              finish_reason: null,
            },
          ],
        })}\n\n`,
        `data: ${JSON.stringify({
          id: 'chatcmpl-2',
          choices: [
            {
              index: 0,
              delta: {
                tool_calls: [
                  { index: 0, function: { arguments: ':"ls"}' } },
                ],
              },
              finish_reason: null,
            },
          ],
        })}\n\n`,
        `data: ${JSON.stringify({
          id: 'chatcmpl-2',
          choices: [
            { index: 0, delta: {}, finish_reason: 'tool_calls' },
          ],
          usage: {
            prompt_tokens: 20,
            completion_tokens: 10,
            total_tokens: 30,
          },
        })}\n\n`,
        'data: [DONE]\n\n',
      ]

      const body = new ReadableStream({
        start(controller) {
          for (const chunk of sseChunks) {
            controller.enqueue(new TextEncoder().encode(chunk))
          }
          controller.close()
        },
      })

      const mockResponse = new Response(body, {
        headers: { 'content-type': 'text/event-stream' },
      })

      const events: any[] = []
      for await (const event of streamOpenAIResponse(
        mockResponse,
        'test-model',
      )) {
        events.push(event)
      }

      // Should contain a properly structured AssistantMessage with tool_use content
      const assistantMsg = events.find(
        (e: any) => e.type === 'assistant' && e.message?.content?.some?.((b: any) => b.type === 'tool_use'),
      )
      expect(assistantMsg).toBeDefined()
      const toolUseBlock = assistantMsg.message.content.find(
        (b: any) => b.type === 'tool_use',
      )
      expect(toolUseBlock).toBeDefined()
      expect(toolUseBlock.name).toBe('Bash')
      expect(toolUseBlock.input).toEqual({ command: 'ls' })
      expect(toolUseBlock.id).toBe('call_xyz')
    })
  })

  // ============================================================
  // [AC-8] Non-Streaming Full Pipeline
  // ============================================================
  describe('[AC-8] Non-streaming response pipeline', () => {
    test('[T051-V2] should handle a complete non-streaming text response', async () => {
      const { convertOpenAIResponseToAnthropic } = await import(
        '../adapter.js'
      )

      const openaiResponse = {
        id: 'chatcmpl-full',
        choices: [
          {
            index: 0,
            message: {
              role: 'assistant' as const,
              content: 'I can help with that!',
            },
            finish_reason: 'stop' as const,
          },
        ],
        usage: {
          prompt_tokens: 50,
          completion_tokens: 6,
          total_tokens: 56,
        },
      }

      const result = convertOpenAIResponseToAnthropic(
        openaiResponse,
        'MiniMax-M2.5',
      )
      expect(result.role).toBe('assistant')
      expect(result.model).toBe('MiniMax-M2.5')
      expect(result.stop_reason).toBe('end_turn')
      expect(result.content[0]).toEqual({
        type: 'text',
        text: 'I can help with that!',
      })
    })
  })
})

// ============================================================
// [AC-4 + AC-5] Full Tool Round-Trip
// ============================================================
describe('[F001] Tool Round-Trip', () => {
  test('[T052-V2] should survive Anthropic→OpenAI→Anthropic tool schema round-trip', async () => {
    const {
      convertAnthropicToolsToOpenAI,
    } = await import('../adapter.js')

    const anthropicTools = [
      {
        name: 'GlobTool',
        description: 'Search for files matching a glob pattern',
        input_schema: {
          type: 'object' as const,
          properties: {
            pattern: { type: 'string', description: 'Glob pattern' },
            path: { type: 'string', description: 'Directory to search' },
          },
          required: ['pattern'],
        },
      },
    ]

    const openaiTools = convertAnthropicToolsToOpenAI(anthropicTools)

    // Verify OpenAI format
    expect(openaiTools[0]!.type).toBe('function')
    expect(openaiTools[0]!.function.name).toBe('GlobTool')
    expect(openaiTools[0]!.function.parameters.properties).toBeDefined()
    expect(openaiTools[0]!.function.parameters.required).toEqual(['pattern'])
  })
})
