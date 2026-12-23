import assert from 'node:assert/strict'
import { test } from 'node:test'
import { createArgonAdapter, PROVIDER, NEON_MODEL } from '../adapter.js'

const user = text => ({ role: 'user', content: [{ type: 'text', text }] })
const textStep = text => ({ type: 'model_output', content: [{ type: 'text', text }] })
function reply(id, tool = false) {
  const events = [
    { event_type: 'interaction.created', interaction: { id, status: 'in_progress' } },
    { event_type: 'step.start', index: 0, step: tool
      ? { type: 'function_call', id: 'call1', name: 'add' } : { type: 'model_output' } },
    { event_type: 'step.delta', index: 0, delta: tool
      ? { type: 'function_call', arguments: { a: 2 } } : { type: 'text', text: 'OK' } },
    { event_type: 'step.stop', index: 0 },
    { event_type: 'interaction.completed', interaction: { id, status: tool ? 'requires_action' : 'completed' } },
  ]
  return new Response(events.map(e => 'data: ' + JSON.stringify(e) + '\n\n').join(''),
    { headers: { 'Content-Type': 'text/event-stream' } })
}

function fixture(t, respond = n => reply('turn-' + n), config = {}, attachments) {
  const original = globalThis.fetch
  t.after(() => { globalThis.fetch = original })
  const requests = []
  globalThis.fetch = async (url, init) => {
    assert.match(String(url), /aiplatform\.googleapis\.com\/.*\/interactions$/)
    requests.push(JSON.parse(init.body))
    return respond(requests.length)
  }
  const ctx = { get: key => key === 'attachments' ? attachments : key === 'launchEnvironment'
    ? { get: name => name === 'GOOGLE_CLOUD_API_KEY' ? { value: 'fixture' } : undefined } : undefined }
  const adapter = createArgonAdapter(ctx, {
    routes: { hasVertex: true, hasVertexNeon: true }, vertexProtocol: 'interactions',
    allowInteractionStorage: true, vertexIncremental: true, ...config,
  })
  const messages = [user('Hello')]
  async function send(override = {}) {
    const request = { provider: PROVIDER, model: NEON_MODEL, sessionId: 'chat', maxTokens: 512,
      system: 'Be concise.', messages: structuredClone(messages), ...override }
    const chunks = []
    for await (const chunk of adapter.stream(request)) chunks.push(chunk)
    const finish = chunks.at(-1)
    if (finish.replayState) {
      const content = chunks.filter(c => c.type === 'block-end').map(c => c.block)
      messages.push({ role: 'assistant', content, source: {
        provider: request.provider, model: request.model, replayState: structuredClone(finish.replayState),
      } })
    }
    return finish.reason
  }
  return { send, messages, requests, adapter }
}

test('Vertex chains three foreground turns, preserving current config and the complete local history', async t => {
  const { send, messages, requests } = fixture(t)
  messages[0] = user('A'.repeat(256 * 1024))
  assert.equal((await send()).kind, 'stop')
  messages.push(user('Next'))
  assert.equal((await send({ system: 'Be precise.' })).kind, 'stop')
  messages.push(user('Last'))
  assert.equal((await send()).kind, 'stop')
  assert.equal(requests.length, 3)
  assert.equal(requests[0].store, true)
  assert.equal(requests[1].system_instruction, 'Be precise.')
  assert.deepEqual(requests.map(b => b.previous_interaction_id), [undefined, 'turn-1', 'turn-2'])
  assert.deepEqual(requests[1].input, [{ type: 'user_input', content: user('Next').content }])
  assert.deepEqual(requests[2].input, [{ type: 'user_input', content: user('Last').content }])
  assert.equal(messages.length, 6)
  assert.ok(!JSON.stringify(messages).includes('turn-1'))
  const sizes = requests.map(r => Buffer.byteLength(JSON.stringify(r)))
  assert.ok(sizes[1] < 1024)
  t.diagnostic('serialized JSON bytes ' + sizes.join(', '))
})

test('Vertex sends the function result against the stored call, keeping tool definitions', async t => {
  const { send, messages, requests } = fixture(t, n => reply('tool-' + n, n === 1))
  const tools = [{ name: 'add', description: 'add one', parameters: {
    type: 'object', properties: { a: { type: 'number' } }, required: ['a'],
  } }]
  assert.equal((await send({ tools })).kind, 'tool-calls')
  messages.push({ role: 'tool', toolCallId: 'call1', content: user('3').content })
  assert.equal((await send({ tools })).kind, 'stop')
  assert.equal(requests[1].previous_interaction_id, 'tool-1')
  assert.deepEqual(requests[1].tools, requests[0].tools)
  assert.deepEqual(requests[1].input.map(s => [s.type, s.call_id]), [['function_result', 'call1']])
})

for (const change of ['branch', 'edit', 'compaction', 'storage off', 'incremental off']) {
  test('Vertex sends the authoritative history after ' + change, async t => {
    const { send, messages, requests } = fixture(t, undefined, {
      allowInteractionStorage: change !== 'storage off', vertexIncremental: change !== 'incremental off',
    })
    assert.equal((await send()).kind, 'stop')
    if (change === 'edit') messages[0] = user('Edited')
    if (change === 'compaction') messages.splice(0, messages.length, user('Summary'))
    messages.push(user('More'))
    assert.equal((await send(change === 'branch' ? { sessionId: 'branch' } : {})).kind, 'stop')
    assert.equal(requests[1].previous_interaction_id, undefined)
    assert.equal(requests[1].store, change !== 'storage off')
    assert.equal(requests[1].input.length, change === 'compaction' ? 2 : 3)
    assert.deepEqual(requests[1].input[0].content, messages[0].content)
  })
}

for (const status of [400, 404, 410]) test('expired Vertex reference rebases once then chains from the replacement ' + status, async t => {
  const { send, messages, requests } = fixture(t, n => n === 2
    ? Response.json({ error: status === 400
      ? { status: 'INVALID_ARGUMENT', param: 'previous_interaction_id' }
      : { status: 'NOT_FOUND' } }, { status }) : reply('turn-' + n))
  await send()
  messages.push(user('Next'))
  assert.equal((await send()).kind, 'stop')
  messages.push(user('Last'))
  assert.equal((await send()).kind, 'stop')
  assert.deepEqual(requests.map(b => b.previous_interaction_id), [undefined, 'turn-1', undefined, 'turn-3'])
  assert.deepEqual(requests[2].input, [...requests[0].input, textStep('OK'), ...requests[1].input])
})

test('a network interruption during a stored Vertex create never triggers another POST', async t => {
  const { send, messages, requests, adapter } = fixture(t, n => {
    if (n === 2) throw Object.assign(new TypeError('connection interrupted'), { code: 'TRANSPORT' })
    return reply('turn-' + n)
  })
  await send()
  messages.push(user('Next'))
  const reason = await send()
  assert.equal(reason.kind, 'error')
  assert.equal(reason.failure.code, 'ARGON_VERTEX_OUTCOME_UNKNOWN')
  const policy = await adapter.providerRetryPolicy(PROVIDER)
  assert.equal(policy.mode, 'normal')
  assert.ok(!policy.retryableCodes.includes(reason.failure.code))
  assert.equal(requests[1].previous_interaction_id, 'turn-1')
  assert.equal(requests.length, 2)
})

test('Vertex sends historical image bytes once and keeps new developer instructions', async t => {
  const data = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=', 'base64')
  const { send, messages, requests } = fixture(t, undefined, {}, {
    readImageRequest: async () => ({ mediaType: 'image/png', data }),
  })
  messages[0].content.push({ type: 'image', attachment: {
    width: 1, height: 1, mediaType: 'image/png', bytes: data.length, attachmentId: 'fixture-pixel',
  } })
  assert.equal((await send()).kind, 'stop')
  messages.push({ role: 'developer', content: user('Use metric units.').content }, user('Next'))
  assert.equal((await send()).kind, 'stop')
  assert.equal(requests[0].input[0].content[1].data, data.toString('base64'))
  assert.equal(requests[1].previous_interaction_id, 'turn-1')
  assert.match(requests[1].system_instruction, /Use metric units/)
  assert.deepEqual(requests[1].input, [{ type: 'user_input', content: user('Next').content }])
})
