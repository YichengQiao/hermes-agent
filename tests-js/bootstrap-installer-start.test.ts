import { expect, it, vi } from 'vitest'

import { requestStart } from '../apps/bootstrap-installer/src/lib/start'

it('reports a refused retry without waiting for a bootstrap event or replaying the command', async () => {
  const start = vi.fn<() => Promise<void>>()
    .mockRejectedValueOnce('Bootstrap is already running')
    .mockResolvedValueOnce(undefined)
  const onFailure = vi.fn()

  await requestStart(start, onFailure)
  expect(onFailure).toHaveBeenCalledWith('Bootstrap is already running')
  expect(start).toHaveBeenCalledTimes(1)

  await requestStart(start, onFailure)
  expect(start).toHaveBeenCalledTimes(2)
  expect(onFailure).toHaveBeenCalledTimes(1)
})

it('shows the message of an IPC error when starting an update', async () => {
  const onFailure = vi.fn()

  await requestStart(() => Promise.reject(new Error('Update unavailable')), onFailure)
  expect(onFailure).toHaveBeenCalledWith('Update unavailable')
})
