/**
 * F001 — OpenAI API 兼容化适配层
 * V1 Tests: Provider 选择 & 模型解析
 * V1 Tests: Invariants 验证
 */
import { describe, expect, test, beforeEach, afterEach } from 'bun:test'

// ============================================================
// [AC-1] Provider Selection
// ============================================================
describe('[F001] Provider Selection', () => {
  // Save original env
  const originalEnv: Record<string, string | undefined> = {}
  const envKeys = [
    'OPENAI_API_KEY',
    'OPENAI_BASE_URL',
    'OPENAI_MODEL',
    'CLAUDE_CODE_USE_BEDROCK',
    'CLAUDE_CODE_USE_VERTEX',
    'CLAUDE_CODE_USE_FOUNDRY',
    'ANTHROPIC_API_KEY',
  ]

  beforeEach(() => {
    for (const key of envKeys) {
      originalEnv[key] = process.env[key]
    }
  })

  afterEach(() => {
    for (const key of envKeys) {
      if (originalEnv[key] === undefined) {
        delete process.env[key]
      } else {
        process.env[key] = originalEnv[key]
      }
    }
    // Clear module cache to re-evaluate getAPIProvider
    // Note: bun test may need module re-import pattern
  })

  describe('[AC-1] OpenAI provider detection', () => {
    test('[T040-V1] should select openai provider when OPENAI_API_KEY and OPENAI_BASE_URL are set', async () => {
      process.env.OPENAI_API_KEY = 'test-key'
      process.env.OPENAI_BASE_URL = 'https://example.com/v1'
      delete process.env.CLAUDE_CODE_USE_BEDROCK
      delete process.env.CLAUDE_CODE_USE_VERTEX
      delete process.env.CLAUDE_CODE_USE_FOUNDRY

      // Dynamic import to pick up env changes
      const { getAPIProvider } = await import(
        '../../../../utils/model/providers.js'
      )
      expect(getAPIProvider()).toBe('openai')
    })

    test('[T041-V1] should NOT select openai when only OPENAI_API_KEY is set (no BASE_URL)', async () => {
      process.env.OPENAI_API_KEY = 'test-key'
      delete process.env.OPENAI_BASE_URL
      delete process.env.CLAUDE_CODE_USE_BEDROCK
      delete process.env.CLAUDE_CODE_USE_VERTEX
      delete process.env.CLAUDE_CODE_USE_FOUNDRY

      const { getAPIProvider } = await import(
        '../../../../utils/model/providers.js'
      )
      // Should fall through to firstParty
      expect(getAPIProvider()).not.toBe('openai')
    })
  })

  // ============================================================
  // [INV-1] Existing providers unaffected
  // ============================================================
  describe('[INV-1] Existing provider paths unchanged', () => {
    test('[T042-V1] should select bedrock when CLAUDE_CODE_USE_BEDROCK is set', async () => {
      delete process.env.OPENAI_API_KEY
      delete process.env.OPENAI_BASE_URL
      process.env.CLAUDE_CODE_USE_BEDROCK = '1'
      delete process.env.CLAUDE_CODE_USE_VERTEX
      delete process.env.CLAUDE_CODE_USE_FOUNDRY

      const { getAPIProvider } = await import(
        '../../../../utils/model/providers.js'
      )
      expect(getAPIProvider()).toBe('bedrock')
    })

    test('[T043-V1] should select vertex when CLAUDE_CODE_USE_VERTEX is set', async () => {
      delete process.env.OPENAI_API_KEY
      delete process.env.OPENAI_BASE_URL
      delete process.env.CLAUDE_CODE_USE_BEDROCK
      process.env.CLAUDE_CODE_USE_VERTEX = '1'
      delete process.env.CLAUDE_CODE_USE_FOUNDRY

      const { getAPIProvider } = await import(
        '../../../../utils/model/providers.js'
      )
      expect(getAPIProvider()).toBe('vertex')
    })

    test('[T044-V1] should select firstParty when no provider env vars are set', async () => {
      delete process.env.OPENAI_API_KEY
      delete process.env.OPENAI_BASE_URL
      delete process.env.CLAUDE_CODE_USE_BEDROCK
      delete process.env.CLAUDE_CODE_USE_VERTEX
      delete process.env.CLAUDE_CODE_USE_FOUNDRY

      const { getAPIProvider } = await import(
        '../../../../utils/model/providers.js'
      )
      expect(getAPIProvider()).toBe('firstParty')
    })
  })

  // ============================================================
  // [INV-2] OpenAI provider only when explicitly configured
  // ============================================================
  describe('[INV-2] No accidental provider switch', () => {
    test('[T045-V1] should NOT select openai when OPENAI_BASE_URL is set without API key', async () => {
      delete process.env.OPENAI_API_KEY
      process.env.OPENAI_BASE_URL = 'https://example.com/v1'
      delete process.env.CLAUDE_CODE_USE_BEDROCK
      delete process.env.CLAUDE_CODE_USE_VERTEX
      delete process.env.CLAUDE_CODE_USE_FOUNDRY

      const { getAPIProvider } = await import(
        '../../../../utils/model/providers.js'
      )
      expect(getAPIProvider()).not.toBe('openai')
    })
  })
})

// ============================================================
// [AC-2] Model Name Passthrough
// ============================================================
describe('[F001] Model Selection', () => {
  describe('[AC-2] OPENAI_MODEL passthrough', () => {
    test('[T046-V1] should use OPENAI_MODEL value as-is for API requests', async () => {
      process.env.OPENAI_API_KEY = 'test-key'
      process.env.OPENAI_BASE_URL = 'https://example.com/v1'
      process.env.OPENAI_MODEL = 'MiniMax-M2.5'

      const { getOpenAIModel } = await import('../adapter.js')
      expect(getOpenAIModel()).toBe('MiniMax-M2.5')
    })

    test('[T047-V1] should handle model names with special characters', async () => {
      process.env.OPENAI_MODEL = 'gpt-4o-2024-05-13'

      const { getOpenAIModel } = await import('../adapter.js')
      expect(getOpenAIModel()).toBe('gpt-4o-2024-05-13')
    })
  })
})

// ============================================================
// [INV-3] No Anthropic headers to OpenAI endpoints
// ============================================================
describe('[F001] Request Headers', () => {
  describe('[INV-3] No Anthropic-specific headers', () => {
    test('[T048-V1] should build request headers with only Authorization and Content-Type', async () => {
      const { buildOpenAIHeaders } = await import('../adapter.js')
      const headers = buildOpenAIHeaders('test-api-key')
      expect(headers['Authorization']).toBe('Bearer test-api-key')
      expect(headers['Content-Type']).toBe('application/json')
      expect(headers['anthropic-beta']).toBeUndefined()
      expect(headers['x-app']).toBeUndefined()
      expect(headers['x-api-key']).toBeUndefined()
    })
  })
})
