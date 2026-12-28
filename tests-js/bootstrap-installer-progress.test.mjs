import { existsSync } from 'node:fs'
import { createRequire } from 'node:module'

import { JSDOM } from 'jsdom'
import { expect, it } from 'vitest'

// The Termux job installs only the TUI, desktop and tests workspaces.
const installer = new URL('../apps/bootstrap-installer/', import.meta.url)
const installed = existsSync(new URL('node_modules', installer))
const fromInstaller = createRequire(new URL('package.json', installer))

it.runIf(installed).each(['install', 'update'])('offers Cancel only for a running install (%s)', async mode => {
  const { createElement } = fromInstaller('react')
  const { renderToStaticMarkup } = fromInstaller('react-dom/server')
  const { default: ProgressScreen } = await import('../apps/bootstrap-installer/src/routes/progress')
  const { $bootstrap, $mode } = await import('../apps/bootstrap-installer/src/store')

  $mode.set(mode)
  const bootstrap = { ...$bootstrap.get(), status: 'running' }
  const screen = JSDOM.fragment(renderToStaticMarkup(createElement(ProgressScreen, { bootstrap })))
  const buttons = Array.from(screen.querySelectorAll('button'), button => button.textContent)

  expect(buttons).toContain('Show details')
  expect(buttons.includes('Cancel')).toBe(mode === 'install')
})
