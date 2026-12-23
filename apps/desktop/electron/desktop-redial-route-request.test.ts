import { expect, test, vi } from 'vitest'

import { createBackendConnectionState } from './backend-connection-state'
import { type ProfileRouteOptions, resolveProfileBackendRoute } from './connection-config'
import { invalidateLocalGatewayRoute, type ProfileApiRouteRequest, sendProfileApiRequest } from './profile-api-redial'

interface FakeDescriptor {
  backend: 'pool' | 'primary'
  baseUrl: string
  gatewayEndpoint?: { instance_id: string }
  profile: string
}

function createFakeRoutingHost() {
  const baseOpts: ProfileRouteOptions = {
    globalRemote: false,
    isolatedBackend: false,
    primaryProfile: 'default',
    profileRemoteOverride: false
  }

  const routeOptions = (_key: string, request?: ProfileApiRouteRequest): ProfileRouteOptions => ({
    ...baseOpts,
    requestMethod: request?.method,
    requestPath: request?.path
  })

  const primary = createBackendConnectionState<never, FakeDescriptor>()
  const pool = new Map<string, { connectionPromise: Promise<FakeDescriptor> }>()
  const generations = new Map<string, number>()

  function dial(backend: FakeDescriptor['backend'], profile: string): Promise<FakeDescriptor> {
    const key = backend === 'primary' ? backend : `pool-${profile}`
    const generation = (generations.get(key) ?? 0) + 1

    generations.set(key, generation)

    return Promise.resolve({
      backend,
      baseUrl: `http://127.0.0.1:${(backend === 'primary' ? 8000 : 9000) + generation}`,
      gatewayEndpoint: { instance_id: `${key}-${generation}` },
      profile
    })
  }

  primary.setPromise(primary.startAttempt(), dial('primary', 'default'))
  pool.set('work', { connectionPromise: dial('pool', 'work') })

  const ensureCalls: Array<{ opts: { passive?: boolean; request: ProfileApiRouteRequest }; profile: string }> = []
  const forgetCalls: Array<{ profile: string; request: ProfileApiRouteRequest }> = []
  const cleared: Array<'primary' | `pool:${string}`> = []

  const ensure = vi.fn(async (profile: string, opts: { passive?: boolean; request: ProfileApiRouteRequest }) => {
    ensureCalls.push({ opts: { passive: opts.passive, request: { ...opts.request } }, profile })
    const route = resolveProfileBackendRoute(profile, routeOptions(profile, opts.request))

    if (route.backend === 'primary') {
      const cached = primary.getPromise()

      if (cached) {return cached}

      const next = dial('primary', 'default')
      primary.setPromise(primary.startAttempt(), next)

      return next
    }

    const entry = pool.get(profile)

    if (entry) {return entry.connectionPromise}

    const connectionPromise = dial('pool', profile)
    pool.set(profile, { connectionPromise })

    return connectionPromise
  })

  const forget = vi.fn(async (profile: string, request: ProfileApiRouteRequest, failed: FakeDescriptor) => {
    forgetCalls.push({ profile, request: { ...request } })
    const retired = await invalidateLocalGatewayRoute({ failed, key: profile, pool, primary, request, routeOptions })

    if (retired) {cleared.push(retired === 'primary' ? 'primary' : `pool:${profile}`)}
  })

  return { cleared, ensure, ensureCalls, forget, forgetCalls, pool, primary }
}

// B2-15: an unscopable mutating REST call keeps its pooled backend only while the routing decision
// sees the request; the stale-ticket redial (ensure + forget) must resolve that same route, or the
// retry lands on the shared primary home (wrong-profile write) and forget clears the primary.
test('stale-ticket redial preserves original method/path/body routing inputs and invalidates only the pooled descriptor', async () => {
  const host = createFakeRoutingHost()
  const rawPath = '/api/not-a-real-route/destroy'
  const payload = { confirm: true, target: 'work-only' }

  const fetch = vi.fn(async (connection: FakeDescriptor, requestPath: string, opts: { body?: unknown; method?: string; timeoutMs: number }) => {
    if (connection.gatewayEndpoint?.instance_id === 'pool-work-1') {
      throw new Error('Gateway ticket bootstrap failed')
    }

    return { instance: connection.gatewayEndpoint?.instance_id, opts, requestPath }
  })

  const sent = await sendProfileApiRequest({
    body: payload,
    ensure: host.ensure,
    fetch,
    forget: host.forget,
    method: 'POST',
    passive: true,
    rawPath,
    requestPath: rawPath,
    routeProfile: 'work',
    timeoutMs: 12_345
  })

  expect(host.cleared).toEqual(['pool:work'])
  expect((await host.primary.getPromise())?.gatewayEndpoint?.instance_id).toBe('primary-1')
  expect(host.forgetCalls).toEqual([{ profile: 'work', request: { method: 'POST', path: rawPath } }])
  expect(host.ensureCalls).toEqual([
    { opts: { passive: true, request: { method: 'POST', path: rawPath } }, profile: 'work' },
    { opts: { passive: true, request: { method: 'POST', path: rawPath } }, profile: 'work' }
  ])
  expect(sent.connection.backend).toBe('pool')
  expect(sent.connection.gatewayEndpoint?.instance_id).toBe('pool-work-2')
  expect(sent.response).toEqual({
    instance: 'pool-work-2',
    opts: { body: payload, method: 'POST', timeoutMs: 12_345, upload: undefined },
    requestPath: rawPath
  })
  expect(fetch).toHaveBeenCalledTimes(2)
})

test.each([
  ['GET', '/api/sessions', 'primary-2'],
  ['POST', '/api/not-a-real-route/destroy', 'pool-work-2']
])('a late ticket failure reuses the replacement for %s %s', async (method, rawPath, expected) => {
  const host = createFakeRoutingHost()
  const route = {
    ensure: host.ensure, forget: host.forget, method, rawPath, requestPath: rawPath, routeProfile: 'work', timeoutMs: 8000
  }
  const first = await host.ensure('work', { request: { method, path: rawPath } })
  const fetch = async (connection: FakeDescriptor) => {
    if (connection === first) {throw new Error('Gateway ticket expired')}
    return connection.gatewayEndpoint?.instance_id
  }

  const late = await sendProfileApiRequest({
    ...route,
    fetch: async connection => {
      if (connection === first) {
        // Another request has already redialed by the time our old ticket fails.
        const sibling = await sendProfileApiRequest({ ...route, fetch })
        expect(sibling.response).toBe(expected)
      }
      return fetch(connection)
    }
  })

  expect(late.response).toBe(expected)
  expect(host.cleared).toHaveLength(1)
})

test('stale-ticket redial on a primary-routed GET invalidates only the primary descriptor', async () => {
  const host = createFakeRoutingHost()
  const rawPath = '/api/sessions'

  const fetch = vi.fn(async (connection: FakeDescriptor) => {
    if (connection.gatewayEndpoint?.instance_id === 'primary-1') {
      throw new Error('Gateway ticket expired')
    }

    return { instance: connection.gatewayEndpoint?.instance_id }
  })

  const sent = await sendProfileApiRequest({
    ensure: host.ensure,
    fetch,
    forget: host.forget,
    method: 'GET',
    rawPath,
    requestPath: '/api/sessions?profile=work',
    routeProfile: 'work',
    timeoutMs: 8_000
  })

  expect(host.cleared).toEqual(['primary'])
  expect((await host.pool.get('work')?.connectionPromise)?.gatewayEndpoint?.instance_id).toBe('pool-work-1')
  expect(sent.connection.backend).toBe('primary')
  expect(sent.connection.gatewayEndpoint?.instance_id).toBe('primary-2')
  expect(sent.response).toEqual({ instance: 'primary-2' })
})

// A remote descriptor mints no local ticket: a request the server may have received is sent once,
// even when its error reads like a stale ticket, and no cached descriptor is forgotten.
test('a remote descriptor is sent once and forgets nothing, even on a stale-looking error', async () => {
  const remote: { baseUrl: string; gatewayEndpoint?: unknown } = { baseUrl: 'https://box.example.test' }
  const ensure = vi.fn(async () => remote)
  const forget = vi.fn()

  const fetch = vi.fn(async () => {
    throw new Error('Gateway ticket bootstrap failed')
  })

  await expect(
    sendProfileApiRequest({
      ensure,
      fetch,
      forget,
      method: 'POST',
      rawPath: '/api/not-a-real-route/destroy',
      requestPath: '/api/not-a-real-route/destroy',
      routeProfile: 'work',
      timeoutMs: 8_000
    })
  ).rejects.toThrow('Gateway ticket')

  expect(ensure).toHaveBeenCalledTimes(1)
  expect(fetch).toHaveBeenCalledTimes(1)
  expect(forget).not.toHaveBeenCalled()
})

test('non-stale errors do not invalidate the cached descriptor or retry the request', async () => {
  const host = createFakeRoutingHost()

  const fetch = vi.fn(async () => {
    throw new Error('500: internal error')
  })

  await expect(
    sendProfileApiRequest({
      body: { a: 1 },
      ensure: host.ensure,
      fetch,
      forget: host.forget,
      method: 'POST',
      rawPath: '/api/not-a-real-route/destroy',
      requestPath: '/api/not-a-real-route/destroy',
      routeProfile: 'work',
      timeoutMs: 8_000
    })
  ).rejects.toThrow('500: internal error')

  expect(host.cleared).toEqual([])
  expect(host.forget).not.toHaveBeenCalled()
  expect(fetch).toHaveBeenCalledTimes(1)
})
