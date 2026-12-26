import { beforeEach, describe, expect, it } from 'vitest'

import { turnController } from '../app/turnController.js'
import { getTurnState, resetTurnState } from '../app/turnStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'

describe('edit previews', () => {
  beforeEach(() => {
    resetUiState()
    resetTurnState()
    turnController.fullReset()
  })

  it.each([
    { focusView: true, inlineDiffs: true },
    { focusView: true, inlineDiffs: false },
    { focusView: false, inlineDiffs: false },
    { focusView: false, inlineDiffs: true }
  ])('settles the active edit under %o', ({ focusView, inlineDiffs }) => {
    turnController.recordToolStart('edit', 'patch', 'foo.ts')
    // The user can switch focus after the tool starts.
    patchUiState({ focusView, inlineDiffs })
    turnController.recordToolComplete({
      inline_diff: '@@\\n-old\\n+new',
      name: 'patch',
      summary: 'patched',
      tool_id: 'edit'
    })

    const { tools, streamSegments, streamPendingTools } = getTurnState()

    expect(tools).toEqual([])
    expect(streamSegments.some(msg => msg.kind === 'diff')).toBe(inlineDiffs && !focusView)
    expect(streamSegments.some(msg => msg.tools?.length) || streamPendingTools.length > 0).toBe(!focusView)
  })
})
