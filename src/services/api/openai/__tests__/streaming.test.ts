/**
 * F001 — OpenAI API 兼容化适配层
 * V1/V2 Tests: SSE 流式解析
 */
import { describe, expect, test } from 'bun:test'

import {
  parseSSELine,
  accumulateToolCallDelta,
  type ToolCallAccumulator,
} from '../streaming.js'

// ============================================================
// [AC-3] SSE Line Parsing
// ============================================================
describe('[F001] OpenAI Streaming', () => {
  describe('[AC-3] SSE line parsing', () => {
    test('[T031-V1] should parse valid data line into chunk object', () => {
      const line =
        'data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}]}'
      const result = parseSSELine(line)
      expect(result).not.toBeNull()
      expect(result!.choices[0]!.delta.content).toBe('hello')
    })

    test('[T032-V1] should return null for [DONE] signal', () => {
      const result = parseSSELine('data: [DONE]')
      expect(result).toBeNull()
    })

    test('[T033-V1] should return null for empty line', () => {
      const result = parseSSELine('')
      expect(result).toBeNull()
    })

    test('[T034-V1] should return null for comment line', () => {
      const result = parseSSELine(': keep-alive')
      expect(result).toBeNull()
    })

    test('[T035-V1] should return null for non-data prefix', () => {
      const result = parseSSELine('event: message')
      expect(result).toBeNull()
    })

    test('[T036-V1] should handle malformed JSON gracefully', () => {
      const result = parseSSELine('data: {invalid json}')
      expect(result).toBeNull()
    })
  })

  // ============================================================
  // [AC-5] Tool Call Delta Accumulation
  // ============================================================
  describe('[AC-5] Tool call delta accumulation', () => {
    test('[T037-V1] should initialize accumulator on first delta with id and name', () => {
      const accumulators = new Map<number, ToolCallAccumulator>()
      const delta = {
        index: 0,
        id: 'call_abc',
        type: 'function' as const,
        function: { name: 'Bash', arguments: '' },
      }
      accumulateToolCallDelta(accumulators, delta)

      expect(accumulators.get(0)).toEqual({
        id: 'call_abc',
        name: 'Bash',
        arguments: '',
      })
    })

    test('[T038-V1] should accumulate arguments across multiple deltas', () => {
      const accumulators = new Map<number, ToolCallAccumulator>()

      accumulateToolCallDelta(accumulators, {
        index: 0,
        id: 'call_abc',
        type: 'function' as const,
        function: { name: 'Bash', arguments: '{"com' },
      })
      accumulateToolCallDelta(accumulators, {
        index: 0,
        function: { arguments: 'mand":' },
      })
      accumulateToolCallDelta(accumulators, {
        index: 0,
        function: { arguments: '"ls"}' },
      })

      expect(accumulators.get(0)!.arguments).toBe('{"command":"ls"}')
    })

    test('[T039-V1] should track multiple tool calls by index', () => {
      const accumulators = new Map<number, ToolCallAccumulator>()

      accumulateToolCallDelta(accumulators, {
        index: 0,
        id: 'call_1',
        type: 'function' as const,
        function: { name: 'Bash', arguments: '{"a":"1"}' },
      })
      accumulateToolCallDelta(accumulators, {
        index: 1,
        id: 'call_2',
        type: 'function' as const,
        function: { name: 'Read', arguments: '{"b":"2"}' },
      })

      expect(accumulators.size).toBe(2)
      expect(accumulators.get(0)!.name).toBe('Bash')
      expect(accumulators.get(1)!.name).toBe('Read')
    })
  })
})
