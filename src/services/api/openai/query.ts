/**
 * OpenAI-compatible query function.
 * Bridges the adapter/streaming modules with the actual HTTP fetch call.
 * Called from queryModel() in claude.ts when provider is 'openai'.
 */
import type { SystemPrompt } from '../../../utils/systemPromptType.js'
import type { Tools, Tool } from '../../../Tool.js'
import type { Message, AssistantMessage, StreamEvent, SystemAPIErrorMessage } from '../../../types/message.js'
import {
  buildOpenAIHeaders,
  convertAnthropicMessagesToOpenAI,
  convertAnthropicToolsToOpenAI,
  convertAnthropicToolChoiceToOpenAI,
  convertOpenAIResponseToAnthropic,
  convertSystemPromptToOpenAI,
  getOpenAIModel,
} from './adapter.js'
import { streamOpenAIResponse } from './streaming.js'
import type { OpenAIChatCompletionRequest, OpenAIChatMessage } from './types.js'
import { logForDebugging } from '../../../utils/debug.js'
import { getProxyFetchOptions } from '../../../utils/proxy.js'

interface QueryOptions {
  model: string
  toolChoice?: { type: string; name?: string }
  maxOutputTokensOverride?: number
  temperatureOverride?: number
  getToolPermissionContext: () => Promise<unknown>
  agents: unknown[]
  allowedAgentTypes?: string[]
  [key: string]: unknown
}

/**
 * Convert internal Message[] to the format expected by convertAnthropicMessagesToOpenAI.
 * Internal messages use {type: 'user'|'assistant', content: ...} but the adapter
 * expects {role: ...}.
 */
function normalizeMessages(
  messages: Message[],
): Array<{ role: string; content: unknown }> {
  return messages
    .filter(m => m.type === 'user' || m.type === 'assistant')
    .map(m => ({
      role: m.type, // 'user' or 'assistant'
      content: (m as any).content,
    }))
}

/**
 * Convert internal Tool[] to the simplified format for the adapter.
 */
async function normalizeTools(
  tools: Tools,
  options: QueryOptions,
): Promise<
  Array<{ name: string; description: string; input_schema: Record<string, unknown> }>
> {
  const result: Array<{
    name: string
    description: string
    input_schema: Record<string, unknown>
  }>  = []

  for (const tool of tools) {
    // Skip tools that aren't enabled
    if ('isEnabled' in tool && typeof tool.isEnabled === 'function') {
      if (!tool.isEnabled()) continue
    }

    let description: string
    if (typeof tool.prompt === 'function') {
      try {
        description = await tool.prompt({
          getToolPermissionContext:
            options.getToolPermissionContext as () => Promise<any>,
          tools,
          agents: options.agents as any[],
          allowedAgentTypes: options.allowedAgentTypes,
        })
      } catch {
        description = tool.description ?? tool.name
      }
    } else {
      description = tool.description ?? tool.name
    }

    // Get input schema — prefer inputJSONSchema, fall back to Zod conversion
    let inputSchema: Record<string, unknown>
    if ('inputJSONSchema' in tool && tool.inputJSONSchema) {
      inputSchema = tool.inputJSONSchema as Record<string, unknown>
    } else if (tool.inputSchema) {
      // Simple Zod-to-JSON fallback: use the shape if available
      try {
        const { zodToJsonSchema } = await import('../../../utils/zodToJsonSchema.js')
        inputSchema = zodToJsonSchema(tool.inputSchema) as Record<string, unknown>
      } catch {
        inputSchema = { type: 'object', properties: {} }
      }
    } else {
      inputSchema = { type: 'object', properties: {} }
    }

    result.push({
      name: tool.name,
      description,
      input_schema: inputSchema,
    })
  }

  return result
}

export async function* queryModelViaOpenAI(
  messages: Message[],
  systemPrompt: SystemPrompt,
  tools: Tools,
  signal: AbortSignal,
  options: QueryOptions,
): AsyncGenerator<StreamEvent | AssistantMessage | SystemAPIErrorMessage, void> {
  const apiKey = process.env.OPENAI_API_KEY
  const baseUrl = process.env.OPENAI_BASE_URL
  const model = getOpenAIModel()

  logForDebugging(`[OpenAI] queryModelViaOpenAI called, model=${model}, baseUrl=${baseUrl}`)

  if (!apiKey || !baseUrl) {
    throw new Error(
      'OPENAI_API_KEY and OPENAI_BASE_URL must be set for openai provider',
    )
  }

  logForDebugging(
    `[OpenAI] Sending request to ${baseUrl}/chat/completions with model=${model}`,
  )

  // Build system message
  const systemMessage = convertSystemPromptToOpenAI(systemPrompt as any)

  // Convert messages
  const normalizedMsgs = normalizeMessages(messages)
  const openaiMessages: OpenAIChatMessage[] = [
    systemMessage,
    ...convertAnthropicMessagesToOpenAI(normalizedMsgs),
  ]

  // Convert tools
  const normalizedTools = await normalizeTools(tools, options)
  const openaiTools = convertAnthropicToolsToOpenAI(normalizedTools)

  // Convert tool choice
  const openaiToolChoice = convertAnthropicToolChoiceToOpenAI(
    options.toolChoice as any,
  )

  // Build request
  const maxTokens =
    options.maxOutputTokensOverride ||
    parseInt(process.env.OPENAI_MAX_TOKENS || '16384', 10)

  const request: OpenAIChatCompletionRequest = {
    model,
    messages: openaiMessages,
    stream: true,
    max_tokens: maxTokens,
    ...(openaiTools.length > 0 && { tools: openaiTools }),
    ...(openaiToolChoice && { tool_choice: openaiToolChoice }),
    ...(options.temperatureOverride !== undefined && {
      temperature: options.temperatureOverride,
    }),
    ...(process.env.OPENAI_TEMPERATURE && {
      temperature: parseFloat(process.env.OPENAI_TEMPERATURE),
    }),
  }

  // Build headers
  const headers = buildOpenAIHeaders(apiKey)

  // Make the request
  const url = `${baseUrl.replace(/\/$/, '')}/chat/completions`

  try {
    const response = await fetch(url, {
      method: 'POST',
      headers,
      body: JSON.stringify(request),
      signal,
    })

    if (!response.ok) {
      const errorText = await response.text()
      logForDebugging(
        `[OpenAI] API error ${response.status}: ${errorText}`,
      )
      throw new Error(
        `OpenAI API error ${response.status}: ${errorText}`,
      )
    }

    // Stream the response
    yield* streamOpenAIResponse(response, model) as any

  } catch (error: unknown) {
    if (error instanceof DOMException && error.name === 'AbortError') {
      return
    }
    logForDebugging(`[OpenAI] Request failed: ${error}`)
    throw error
  }
}
