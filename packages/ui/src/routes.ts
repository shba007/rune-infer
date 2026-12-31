import type { RouteLocationRaw, RouteRecordRaw, RouterScrollBehavior } from 'vue-router'

declare module 'vue-router' {
  interface RouteMeta {
    title: string
  }
}

/** Links copied from dashboards that kept the page in the part after `#`. */
export function fromHash(hash: string): RouteLocationRaw | undefined {
  const [, name = '', rest = ''] = /^#([^/]*)\/?(.*)$/.exec(hash) ?? []
  let id: string | undefined
  try {
    id = decodeURIComponent(rest) || undefined
  } catch {
    // Not an address the dashboard made.
  }
  if (['api', 'activity', 'request-trace'].includes(name)) {
    return { name: 'api', params: { id: /^\d+$/.test(rest) ? rest : undefined }, replace: true }
  }
  if (name === 'models') return { name, params: { id }, replace: true }
  if (name === 'storage') return { name: 'models', replace: true }
  return ['workers', 'engines', 'logs'].includes(name) ? { name, replace: true } : undefined
}

export const routes: RouteRecordRaw[] = [
  {
    path: '/',
    name: 'overview',
    meta: { title: 'Overview' },
    component: () => import('./pages/Overview.vue'),
    beforeEnter: ({ hash }) => fromHash(hash) ?? true,
  },
  { path: '/api/:id(\\d+)?', name: 'api', meta: { title: 'API' }, component: () => import('./pages/Api.vue') },
  { path: '/workers', name: 'workers', meta: { title: 'Workers' }, component: () => import('./pages/Workers.vue') },
  { path: '/engines', name: 'engines', meta: { title: 'Engines' }, component: () => import('./pages/Engines.vue') },
  { path: '/models/:id?', name: 'models', meta: { title: 'Models' }, component: () => import('./pages/Models.vue') },
  { path: '/logs', name: 'logs', meta: { title: 'Logs' }, component: () => import('./pages/Logs.vue') },
  { path: '/:rest(.*)*', redirect: { name: 'overview' } },
]

/** Another page starts at its top. Choosing something on the same page leaves the position alone. */
export const scrollBehavior: RouterScrollBehavior = (to, from, saved) =>
  saved ?? (to.name === from.name ? false : { left: 0, top: 0 })
