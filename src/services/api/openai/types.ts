/**
 * OpenAI Chat Completions API type definitions.
 * Used by the adapter layer to convert between Anthropic and OpenAI formats.
 */

// ─── Request Types ───────────────────────────────────────────

export interface OpenAIChatCompletionRequest {
  model: string
  messages: OpenAIChatMessage[]
  tools?: OpenAITool[]
  tool_choice?:
    | 'auto'
    | 'none'
    | 'required'
    | { type: 'function'; function: { name: string } }
  stream?: boolean
  max_tokens?: number
  temperature?: number
  stop?: string[]
}

export interface OpenAIChatMessage {
  role: 'system' | 'user' | 'assistant' | 'tool'
  content: string | null
  tool_calls?: OpenAIToolCall[]
  tool_call_id?: string
}

export interface OpenAIToolCall {
  id: string
  type: 'function'
  function: {
    name: string
    arguments: string
  }
}

export interface OpenAITool {
  type: 'function'
  function: {
    name: string
    description: string
    parameters: Record<string, unknown>
  }
}

// ─── Response Types ──────────────────────────────────────────

export interface OpenAIChatCompletion {
  id: string
  choices: OpenAIChatCompletionChoice[]
  usage?: OpenAIUsage
}

export interface OpenAIChatCompletionChoice {
  index: number
  message: OpenAIChatMessage
  finish_reason: OpenAIFinishReason
}

export type OpenAIFinishReason = 'stop' | 'tool_calls' | 'length' | null

// ─── Streaming Types ─────────────────────────────────────────

export interface OpenAIChatCompletionChunk {
  id: string
  choices: OpenAIChatCompletionChunkChoice[]
  usage?: OpenAIUsage
}

export interface OpenAIChatCompletionChunkChoice {
  index: number
  delta: OpenAIChatCompletionDelta
  finish_reason: OpenAIFinishReason
}

export interface OpenAIChatCompletionDelta {
  role?: 'assistant'
  content?: string | null
  tool_calls?: OpenAIToolCallDelta[]
}

export interface OpenAIToolCallDelta {
  index: number
  id?: string
  type?: 'function'
  function?: {
    name?: string
    arguments?: string
  }
}

// ─── Common ──────────────────────────────────────────────────

export interface OpenAIUsage {
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
}
