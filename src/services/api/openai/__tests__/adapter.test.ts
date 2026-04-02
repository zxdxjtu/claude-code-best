/**
 * F001 — OpenAI API 兼容化适配层
 * V1 Unit Tests: 纯数据转换逻辑验证
 */
import { describe, expect, test } from 'bun:test'

// Adapter functions to be implemented
import {
  convertAnthropicMessagesToOpenAI,
  convertAnthropicToolsToOpenAI,
  convertAnthropicToolChoiceToOpenAI,
  convertOpenAIResponseToAnthropic,
  convertSystemPromptToOpenAI,
  mapOpenAIFinishReasonToAnthropic,
  mapOpenAIUsageToAnthropic,
  stripThinkingBlocks,
} from '../adapter.js'

// ============================================================
// [AC-6] System Prompt Conversion
// ============================================================
describe('[F001] OpenAI Adapter', () => {
  describe('[AC-6] System prompt → system message', () => {
    test('[T001-V1] should convert string system prompt to OpenAI system message', () => {
      const result = convertSystemPromptToOpenAI('You are a helpful assistant.')
      expect(result).toEqual({
        role: 'system',
        content: 'You are a helpful assistant.',
      })
    })

    test('[T002-V1] should convert array system prompt to single concatenated system message', () => {
      const result = convertSystemPromptToOpenAI([
        { type: 'text', text: 'Part 1.' },
        { type: 'text', text: 'Part 2.' },
      ])
      expect(result).toEqual({
        role: 'system',
        content: 'Part 1.\nPart 2.',
      })
    })

    test('[T003-V1] should handle empty system prompt', () => {
      const result = convertSystemPromptToOpenAI('')
      expect(result).toEqual({
        role: 'system',
        content: '',
      })
    })
  })

  // ============================================================
  // [AC-4] Tool Schema Conversion (Anthropic → OpenAI)
  // ============================================================
  describe('[AC-4] Tool schema conversion', () => {
    test('[T004-V1] should convert Anthropic tool to OpenAI function format', () => {
      const anthropicTool = {
        name: 'Bash',
        description: 'Execute a shell command',
        input_schema: {
          type: 'object' as const,
          properties: {
            command: { type: 'string', description: 'The command to run' },
          },
          required: ['command'],
        },
      }

      const result = convertAnthropicToolsToOpenAI([anthropicTool])
      expect(result).toEqual([
        {
          type: 'function',
          function: {
            name: 'Bash',
            description: 'Execute a shell command',
            parameters: {
              type: 'object',
              properties: {
                command: { type: 'string', description: 'The command to run' },
              },
              required: ['command'],
            },
          },
        },
      ])
    })

    test('[T005-V1] should convert multiple tools', () => {
      const tools = [
        {
          name: 'Read',
          description: 'Read a file',
          input_schema: { type: 'object' as const, properties: {} },
        },
        {
          name: 'Write',
          description: 'Write a file',
          input_schema: { type: 'object' as const, properties: {} },
        },
      ]
      const result = convertAnthropicToolsToOpenAI(tools)
      expect(result).toHaveLength(2)
      expect(result[0]!.function.name).toBe('Read')
      expect(result[1]!.function.name).toBe('Write')
    })

    test('[T006-V1] should return empty array for empty tools', () => {
      const result = convertAnthropicToolsToOpenAI([])
      expect(result).toEqual([])
    })
  })

  // ============================================================
  // [AC-7] Tool Choice Conversion
  // ============================================================
  describe('[AC-7] Tool choice mapping', () => {
    test('[T007-V1] should map Anthropic auto tool_choice to OpenAI auto', () => {
      const result = convertAnthropicToolChoiceToOpenAI({ type: 'auto' })
      expect(result).toBe('auto')
    })

    test('[T008-V1] should map Anthropic specific tool to OpenAI function choice', () => {
      const result = convertAnthropicToolChoiceToOpenAI({
        type: 'tool',
        name: 'Bash',
      })
      expect(result).toEqual({
        type: 'function',
        function: { name: 'Bash' },
      })
    })

    test('[T009-V1] should map Anthropic any to OpenAI required', () => {
      const result = convertAnthropicToolChoiceToOpenAI({ type: 'any' })
      expect(result).toBe('required')
    })

    test('[T010-V1] should return undefined for undefined tool_choice', () => {
      const result = convertAnthropicToolChoiceToOpenAI(undefined)
      expect(result).toBeUndefined()
    })
  })

  // ============================================================
  // [AC-6] Message Conversion (Anthropic → OpenAI)
  // ============================================================
  describe('[AC-6] Message format conversion (Anthropic → OpenAI)', () => {
    test('[T011-V1] should convert user text message', () => {
      const messages = [
        {
          role: 'user' as const,
          content: [{ type: 'text' as const, text: 'hello' }],
        },
      ]
      const result = convertAnthropicMessagesToOpenAI(messages)
      expect(result).toEqual([{ role: 'user', content: 'hello' }])
    })

    test('[T012-V1] should convert user string content', () => {
      const messages = [{ role: 'user' as const, content: 'hello' }]
      const result = convertAnthropicMessagesToOpenAI(messages)
      expect(result).toEqual([{ role: 'user', content: 'hello' }])
    })

    test('[T013-V1] should convert assistant text message', () => {
      const messages = [
        {
          role: 'assistant' as const,
          content: [{ type: 'text' as const, text: 'hi there' }],
        },
      ]
      const result = convertAnthropicMessagesToOpenAI(messages)
      expect(result).toEqual([
        { role: 'assistant', content: 'hi there' },
      ])
    })

    test('[T014-V1] should convert assistant message with tool_use to tool_calls', () => {
      const messages = [
        {
          role: 'assistant' as const,
          content: [
            { type: 'text' as const, text: 'Let me check.' },
            {
              type: 'tool_use' as const,
              id: 'call_123',
              name: 'Bash',
              input: { command: 'ls' },
            },
          ],
        },
      ]
      const result = convertAnthropicMessagesToOpenAI(messages)
      expect(result).toEqual([
        {
          role: 'assistant',
          content: 'Let me check.',
          tool_calls: [
            {
              id: 'call_123',
              type: 'function',
              function: {
                name: 'Bash',
                arguments: '{"command":"ls"}',
              },
            },
          ],
        },
      ])
    })

    test('[T015-V1] should convert tool_result to OpenAI tool role message', () => {
      const messages = [
        {
          role: 'user' as const,
          content: [
            {
              type: 'tool_result' as const,
              tool_use_id: 'call_123',
              content: 'file1.txt\nfile2.txt',
            },
          ],
        },
      ]
      const result = convertAnthropicMessagesToOpenAI(messages)
      expect(result).toEqual([
        {
          role: 'tool',
          tool_call_id: 'call_123',
          content: 'file1.txt\nfile2.txt',
        },
      ])
    })

    test('[T016-V1] should handle multiple tool_results in a single user message', () => {
      const messages = [
        {
          role: 'user' as const,
          content: [
            {
              type: 'tool_result' as const,
              tool_use_id: 'call_1',
              content: 'result1',
            },
            {
              type: 'tool_result' as const,
              tool_use_id: 'call_2',
              content: 'result2',
            },
          ],
        },
      ]
      const result = convertAnthropicMessagesToOpenAI(messages)
      expect(result).toHaveLength(2)
      expect(result[0]).toEqual({
        role: 'tool',
        tool_call_id: 'call_1',
        content: 'result1',
      })
      expect(result[1]).toEqual({
        role: 'tool',
        tool_call_id: 'call_2',
        content: 'result2',
      })
    })
  })

  // ============================================================
  // [AC-11] Thinking Block Stripping
  // ============================================================
  describe('[AC-11] Strip thinking blocks', () => {
    test('[T017-V1] should remove thinking blocks from content array', () => {
      const content = [
        { type: 'thinking' as const, thinking: 'I need to...' },
        { type: 'text' as const, text: 'Here is the answer.' },
      ]
      const result = stripThinkingBlocks(content)
      expect(result).toEqual([
        { type: 'text', text: 'Here is the answer.' },
      ])
    })

    test('[T018-V1] should return content unchanged when no thinking blocks', () => {
      const content = [
        { type: 'text' as const, text: 'hello' },
        {
          type: 'tool_use' as const,
          id: 'x',
          name: 'Bash',
          input: { command: 'ls' },
        },
      ]
      const result = stripThinkingBlocks(content)
      expect(result).toEqual(content)
    })

    test('[T019-V1] should handle empty content array', () => {
      const result = stripThinkingBlocks([])
      expect(result).toEqual([])
    })
  })

  // ============================================================
  // [AC-9] Stop Reason Mapping
  // ============================================================
  describe('[AC-9] Stop reason mapping', () => {
    test('[T020-V1] should map "stop" to "end_turn"', () => {
      expect(mapOpenAIFinishReasonToAnthropic('stop')).toBe('end_turn')
    })

    test('[T021-V1] should map "tool_calls" to "tool_use"', () => {
      expect(mapOpenAIFinishReasonToAnthropic('tool_calls')).toBe('tool_use')
    })

    test('[T022-V1] should map "length" to "max_tokens"', () => {
      expect(mapOpenAIFinishReasonToAnthropic('length')).toBe('max_tokens')
    })

    test('[T023-V1] should map null to "end_turn"', () => {
      expect(mapOpenAIFinishReasonToAnthropic(null)).toBe('end_turn')
    })
  })

  // ============================================================
  // [AC-10] Usage Mapping
  // ============================================================
  describe('[AC-10] Token usage mapping', () => {
    test('[T024-V1] should map OpenAI usage to Anthropic format', () => {
      const openaiUsage = {
        prompt_tokens: 100,
        completion_tokens: 50,
        total_tokens: 150,
      }
      const result = mapOpenAIUsageToAnthropic(openaiUsage)
      expect(result).toEqual({
        input_tokens: 100,
        output_tokens: 50,
      })
    })

    test('[T025-V1] should handle undefined usage gracefully', () => {
      const result = mapOpenAIUsageToAnthropic(undefined)
      expect(result).toEqual({
        input_tokens: 0,
        output_tokens: 0,
      })
    })
  })

  // ============================================================
  // [AC-8] Full Response Conversion (OpenAI → Anthropic)
  // ============================================================
  describe('[AC-8] Full response conversion (OpenAI → Anthropic)', () => {
    test('[T026-V1] should convert text-only response', () => {
      const openaiResponse = {
        id: 'chatcmpl-123',
        choices: [
          {
            index: 0,
            message: {
              role: 'assistant' as const,
              content: 'Hello! How can I help?',
            },
            finish_reason: 'stop' as const,
          },
        ],
        usage: {
          prompt_tokens: 10,
          completion_tokens: 6,
          total_tokens: 16,
        },
      }
      const result = convertOpenAIResponseToAnthropic(openaiResponse, 'test-model')
      expect(result.content).toEqual([
        { type: 'text', text: 'Hello! How can I help?' },
      ])
      expect(result.stop_reason).toBe('end_turn')
      expect(result.usage.input_tokens).toBe(10)
      expect(result.usage.output_tokens).toBe(6)
      expect(result.model).toBe('test-model')
      expect(result.role).toBe('assistant')
    })

    test('[T027-V1] should convert response with tool_calls', () => {
      const openaiResponse = {
        id: 'chatcmpl-456',
        choices: [
          {
            index: 0,
            message: {
              role: 'assistant' as const,
              content: null,
              tool_calls: [
                {
                  id: 'call_abc',
                  type: 'function' as const,
                  function: {
                    name: 'Bash',
                    arguments: '{"command":"ls -la"}',
                  },
                },
              ],
            },
            finish_reason: 'tool_calls' as const,
          },
        ],
        usage: {
          prompt_tokens: 20,
          completion_tokens: 15,
          total_tokens: 35,
        },
      }
      const result = convertOpenAIResponseToAnthropic(openaiResponse, 'test-model')
      expect(result.stop_reason).toBe('tool_use')
      expect(result.content).toEqual([
        {
          type: 'tool_use',
          id: 'call_abc',
          name: 'Bash',
          input: { command: 'ls -la' },
        },
      ])
    })

    test('[T028-V1] should convert response with both text and tool_calls', () => {
      const openaiResponse = {
        id: 'chatcmpl-789',
        choices: [
          {
            index: 0,
            message: {
              role: 'assistant' as const,
              content: 'Let me check.',
              tool_calls: [
                {
                  id: 'call_xyz',
                  type: 'function' as const,
                  function: {
                    name: 'Read',
                    arguments: '{"file_path":"/tmp/test.txt"}',
                  },
                },
              ],
            },
            finish_reason: 'tool_calls' as const,
          },
        ],
        usage: { prompt_tokens: 5, completion_tokens: 10, total_tokens: 15 },
      }
      const result = convertOpenAIResponseToAnthropic(openaiResponse, 'test-model')
      expect(result.content).toHaveLength(2)
      expect(result.content[0]).toEqual({
        type: 'text',
        text: 'Let me check.',
      })
      expect(result.content[1]).toEqual({
        type: 'tool_use',
        id: 'call_xyz',
        name: 'Read',
        input: { file_path: '/tmp/test.txt' },
      })
      expect(result.stop_reason).toBe('tool_use')
    })

    test('[T029-V1] should handle response with no usage field', () => {
      const openaiResponse = {
        id: 'chatcmpl-nousage',
        choices: [
          {
            index: 0,
            message: { role: 'assistant' as const, content: 'ok' },
            finish_reason: 'stop' as const,
          },
        ],
      }
      const result = convertOpenAIResponseToAnthropic(openaiResponse, 'test-model')
      expect(result.usage.input_tokens).toBe(0)
      expect(result.usage.output_tokens).toBe(0)
    })

    test('[T030-V1] should handle empty content response', () => {
      const openaiResponse = {
        id: 'chatcmpl-empty',
        choices: [
          {
            index: 0,
            message: { role: 'assistant' as const, content: null },
            finish_reason: 'stop' as const,
          },
        ],
      }
      const result = convertOpenAIResponseToAnthropic(openaiResponse, 'test-model')
      expect(result.content).toEqual([])
      expect(result.stop_reason).toBe('end_turn')
    })
  })
})
