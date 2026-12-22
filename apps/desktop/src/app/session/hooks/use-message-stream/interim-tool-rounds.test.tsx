import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup, fireEvent, render, waitFor, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime } from '@/components/assistant-ui/test-utils'
import { Thread } from '@/components/assistant-ui/thread'
import { chatMessageText, toChatMessages } from '@/lib/chat-messages'
import { coalesceToolOnlyAssistants, createToolMergeCache, toRuntimeMessage } from '@/lib/chat-runtime'
import type { SessionMessage } from '@/types/hermes'

import { renderMessageStream } from './test-harness'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it.each(['live', 'reload'] as const)('keeps a streamed report before three tool calls on %s', async surface => {
  stubThreadEnvironment()
  stubThreadViewportSize()
  const sid = 'streamed-report'
  const stream = renderMessageStream(sid)
  const emit = (type: GatewayEvent['type'], payload: GatewayEvent['payload']) =>
    act(() => stream.handleEvent({ type, payload, session_id: sid }))
  const start = 'The inventory contains twelve devices.'
  const end = 'The remaining two devices are offline.'
  const report = [start, 'The last sync completed before the maintenance window. '.repeat(25).trim(), end].join('\n\n')
  const closer = 'Verification complete.'
  const rows: SessionMessage[] = [{ id: 1, role: 'user', content: 'Review the inventory.', timestamp: 1 }]

  stream.states.set(sid, { ...stream.state(), messages: toChatMessages(rows) })
  await emit('message.start', {})
  await emit('message.delta', { text: report.slice(0, 150), timestamp: 2 })
  await emit('message.delta', { text: report.slice(150), timestamp: 2 })
  await emit('message.interim', { text: report, already_streamed: true, timestamp: 2 })
  for (const id of [2, 4, 6]) {
    const tool = { name: 'terminal', tool_id: 'lookup-' + id, args: { command: 'pwd' } }
    await emit('tool.start', { ...tool, timestamp: id })
    await emit('tool.complete', { ...tool, result: 'ok', timestamp: id + 1 })
    rows.push(
      {
        id,
        role: 'assistant',
        content: id === 2 ? report : '',
        timestamp: id,
        tool_calls: [
          { id: tool.tool_id, type: 'function', function: { name: tool.name, arguments: JSON.stringify(tool.args) } }
        ]
      },
      { id: id + 1, role: 'tool', content: 'ok', tool_call_id: tool.tool_id, tool_name: tool.name, timestamp: id + 1 }
    )
  }
  await emit('message.delta', { text: closer, timestamp: 8 })
  await emit('message.complete', {
    text: closer,
    persisted_turn: { row_ids: [1, 2, 3, 4, 5, 6, 7, 8], user_row_id: 1, final_assistant_row_id: 8, complete: true }
  })
  rows.push({ id: 8, role: 'assistant', content: closer, timestamp: 8 })
  const messages = surface === 'live' ? stream.state().messages : toChatMessages(rows)
  expect(messages.map(chatMessageText).join('\n')).toContain(report)
  const drawn = coalesceToolOnlyAssistants(messages, createToolMergeCache()).map(toRuntimeMessage)
  const view = render(
    <ThreadRuntime messages={drawn}>
      <Thread />
    </ThreadRuntime>
  )
  const summary = () => view.container.querySelector<HTMLElement>('[data-slot="aui_turn-work-summary"]')
  await waitFor(() => expect(summary()).not.toBeNull())
  const counts = () => [start, end, closer].map(text => view.queryAllByText(text).length)
  const folded = counts()
  fireEvent.click(within(summary()!).getByRole('button'))
  const expanded = counts()
  fireEvent.click(within(summary()!).getByRole('button'))
  const refolded = counts()
  expect({ folded, expanded, refolded }).toEqual({ folded: [1, 1, 1], expanded: [1, 1, 1], refolded: [1, 1, 1] })
})
