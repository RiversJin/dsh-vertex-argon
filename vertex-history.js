import { canonicalizeJsonKeys, contentHash, historyHash } from './interactions-input.js'

// Keep opaque IDs local to one adapter instance. A restart, eviction or config
// change just causes a fresh upload. Never trust an ID supplied by the session.
const MAX_SESSIONS = 128
const MAX_AGE_MS = 6 * 24 * 60 * 60 * 1000
const digest = steps => contentHash(canonicalizeJsonKeys(steps))

function suffixFor(head, options, input) {
  if (!head || head.expires <= Date.now() || input.length <= head.length) return
  const assistant = options.messages[head.messageCount]
  if (assistant?.role !== 'assistant' || !assistant.source?.replayState?.response) return
  if (contentHash(assistant.content) !== head.answer ||
      historyHash(options.messages.slice(0, head.messageCount)) !== head.history) return
  // Bind the actual rendered multimodal input, including tool results, images
  // and signed output. A local attachment or the replay envelope may change.
  if (digest(input.slice(0, head.length)) !== head.prefix) return
  const suffix = input.slice(head.length)
  if (suffix.every(step => step.type === 'user_input' || step.type === 'function_result')) return suffix
}

export class VertexHistory {
  #heads = new Map()

  clear() {
    // In-flight calls still reference their old map and cannot repopulate this one.
    this.#heads = new Map()
  }

  prepare(options, connection, body) {
    if (!body.store || body.background || connection.route !== 'google-vertex' ||
        !options.sessionId || options.purpose || !connection.principalHash) return
    const heads = this.#heads
    const key = contentHash([options.sessionId, options.provider, options.model,
      body.model, connection.endpoint, connection.principalHash])
    const head = heads.get(key)
    const input = body.input
    const suffix = suffixFor(head, options, input)
    // Configuration (system instruction, tools, thinking, etc.) is per turn.
    // Keep the complete local body available for a rejected parent ID.
    return {
      body: suffix ? { ...body, previous_interaction_id: head.id, input: suffix } : body,
      forget() {
        if (heads.get(key) === head) heads.delete(key)
      },
      commit(id, replay) {
        if (typeof id !== 'string' || !id.trim() || id.length > 4096 || !replay?.steps?.length) return
        const steps = input.concat(replay.steps)
        heads.delete(key)
        heads.set(key, {
          id, length: steps.length, prefix: digest(steps), expires: Date.now() + MAX_AGE_MS,
          messageCount: options.messages.length, history: replay.historyHash, answer: replay.contentHash,
        })
        if (heads.size > MAX_SESSIONS) heads.delete(heads.keys().next().value)
      },
    }
  }
}
