/**
 * OpenAI ⇄ Anthropic format adapter.
 * Converts request/response formats at the API boundary.
 */
import type {
  OpenAIChatCompletion,
  OpenAIChatMessage,
  OpenAIFinishReason,
  OpenAITool,
  OpenAIUsage,
} from './types.js'

// ─── Stop Reason Mapping (AC-9) ─────────────────────────────

export function mapOpenAIFinishReasonToAnthropic(
  reason: OpenAIFinishReason,
): string {
  switch (reason) {
    case 'stop':
      return 'end_turn'
    case 'tool_calls':
      return 'tool_use'
    case 'length':
      return 'max_tokens'
    case null:
    default:
      return 'end_turn'
  }
}

// ─── Usage Mapping (AC-10) ───────────────────────────────────

export function mapOpenAIUsageToAnthropic(
  usage: OpenAIUsage | undefined,
): { input_tokens: number; output_tokens: number } {
  if (!usage) {
    return { input_tokens: 0, output_tokens: 0 }
  }
  return {
    input_tokens: usage.prompt_tokens,
    output_tokens: usage.completion_tokens,
  }
}

// ─── Headers (INV-3) ─────────────────────────────────────────

export function buildOpenAIHeaders(
  apiKey: string,
): Record<string, string> {
  return {
    Authorization: `Bearer ${apiKey}`,
    'Content-Type': 'application/json',
  }
}

// ─── Model (AC-2) ────────────────────────────────────────────

export function getOpenAIModel(): string {
  return process.env.OPENAI_MODEL || 'gpt-4'
}

// ─── System Prompt Conversion (AC-6) ─────────────────────────

export function convertSystemPromptToOpenAI(
  systemPrompt: string | Array<{ type: string; text: string }>,
): OpenAIChatMessage {
  let content: string
  if (typeof systemPrompt === 'string') {
    content = systemPrompt
  } else {
    content = systemPrompt
      .map(block => block.text)
      .join('\n')
  }
  return { role: 'system', content }
}

// ─── Thinking Block Stripping (AC-11) ────────────────────────

export function stripThinkingBlocks(
  content: Array<Record<string, unknown>>,
): Array<Record<string, unknown>> {
  return content.filter(block => block.type !== 'thinking')
}

// ─── Message Conversion: Anthropic → OpenAI (AC-6) ──────────

export function convertAnthropicMessagesToOpenAI(
  messages: Array<{ role: string; content: unknown }>,
): OpenAIChatMessage[] {
  const result: OpenAIChatMessage[] = []

  for (const msg of messages) {
    // String content — simple text message
    if (typeof msg.content === 'string') {
      result.push({
        role: msg.role as OpenAIChatMessage['role'],
        content: msg.content,
      })
      continue
    }

    // Array content — need to inspect blocks
    if (Array.isArray(msg.content)) {
      const blocks = msg.content as Array<Record<string, unknown>>

      // Check if this is a user message containing tool_result blocks
      const toolResultBlocks = blocks.filter(b => b.type === 'tool_result')
      if (toolResultBlocks.length > 0) {
        // Each tool_result becomes a separate {role: "tool"} message
        for (const tr of toolResultBlocks) {
          result.push({
            role: 'tool',
            content: String(tr.content ?? ''),
            tool_call_id: String(tr.tool_use_id),
          })
        }
        continue
      }

      // Filter out thinking blocks
      const filteredBlocks = stripThinkingBlocks(blocks)

      // Extract text content
      const textBlocks = filteredBlocks.filter(b => b.type === 'text')
      const textContent = textBlocks.map(b => String(b.text)).join('')

      // Extract tool_use blocks → tool_calls
      const toolUseBlocks = filteredBlocks.filter(b => b.type === 'tool_use')

      if (msg.role === 'assistant') {
        const openaiMsg: OpenAIChatMessage = {
          role: 'assistant',
          content: textContent || null,
        }
        if (toolUseBlocks.length > 0) {
          openaiMsg.content = textContent || null
          openaiMsg.tool_calls = toolUseBlocks.map(tu => ({
            id: String(tu.id),
            type: 'function' as const,
            function: {
              name: String(tu.name),
              arguments:
                typeof tu.input === 'string'
                  ? tu.input
                  : JSON.stringify(tu.input),
            },
          }))
        }
        result.push(openaiMsg)
      } else {
        // user or other role with text content
        result.push({
          role: msg.role as OpenAIChatMessage['role'],
          content: textContent,
        })
      }
    }
  }

  return result
}

// ─── Tool Schema Conversion: Anthropic → OpenAI (AC-4) ──────

export function convertAnthropicToolsToOpenAI(
  tools: Array<{
    name: string
    description: string
    input_schema: Record<string, unknown>
  }>,
): OpenAITool[] {
  return tools.map(tool => ({
    type: 'function' as const,
    function: {
      name: tool.name,
      description: tool.description,
      parameters: tool.input_schema as Record<string, unknown>,
    },
  }))
}

// ─── Tool Choice Conversion (AC-7) ──────────────────────────

export function convertAnthropicToolChoiceToOpenAI(
  toolChoice:
    | { type: string; name?: string }
    | undefined,
):
  | 'auto'
  | 'required'
  | { type: 'function'; function: { name: string } }
  | undefined {
  if (!toolChoice) return undefined

  switch (toolChoice.type) {
    case 'auto':
      return 'auto'
    case 'any':
      return 'required'
    case 'tool':
      return {
        type: 'function',
        function: { name: toolChoice.name! },
      }
    default:
      return 'auto'
  }
}

// ─── Response Conversion: OpenAI → Anthropic (AC-8) ─────────

export function convertOpenAIResponseToAnthropic(
  response: OpenAIChatCompletion,
  model: string,
): {
  id: string
  type: string
  role: string
  model: string
  content: Array<Record<string, unknown>>
  stop_reason: string
  usage: { input_tokens: number; output_tokens: number }
} {
  const choice = response.choices[0]
  if (!choice) {
    return {
      id: response.id,
      type: 'message',
      role: 'assistant',
      model,
      content: [],
      stop_reason: 'end_turn',
      usage: mapOpenAIUsageToAnthropic(response.usage),
    }
  }

  const contentBlocks: Array<Record<string, unknown>> = []
  const message = choice.message

  // Add text content block
  if (message.content) {
    contentBlocks.push({ type: 'text', text: message.content })
  }

  // Convert tool_calls to tool_use blocks
  if (message.tool_calls) {
    for (const tc of message.tool_calls) {
      let parsedInput: unknown
      try {
        parsedInput = JSON.parse(tc.function.arguments)
      } catch {
        parsedInput = tc.function.arguments
      }
      contentBlocks.push({
        type: 'tool_use',
        id: tc.id,
        name: tc.function.name,
        input: parsedInput,
      })
    }
  }

  return {
    id: response.id,
    type: 'message',
    role: 'assistant',
    model,
    content: contentBlocks,
    stop_reason: mapOpenAIFinishReasonToAnthropic(choice.finish_reason),
    usage: mapOpenAIUsageToAnthropic(response.usage),
  }
}
