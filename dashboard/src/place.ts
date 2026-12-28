/** Where the dashboard is, kept in the address so reload, Back and a copied link all work. */
export interface Place { tab: string; item?: string }

const names: Record<string, string> = {
  overview: 'overview', activity: 'api', workers: 'workers', engines: 'engines',
  catalog: 'models', logs: 'logs',
};

export const address = (tab: string, item?: string | number) =>
  `#${names[tab]}${item === undefined ? '' : `/${encodeURIComponent(item)}`}`;

export function place(): Place {
  const [, name, rest] = /^#([^/]*)\/?(.*)$/.exec(location.hash) ?? [];
  let item: string | undefined;
  try { item = rest ? decodeURIComponent(rest) : undefined; } catch { /* Not an address made here. */ }
  // Links copied from older versions.
  if (name === 'request-trace' || name === 'activity') return { tab: 'activity', item };
  if (name === 'storage') return { tab: 'catalog' };
  const tab = Object.keys(names).find(key => names[key] === name);
  return tab ? { tab, item } : { tab: 'overview' };
}

/** Names what a page chose by itself, without telling it and without a step for Back. */
export function settle(tab: string, item: string | number) {
  history.replaceState(null, '', address(tab, item));
}

/** Goes somewhere. Everything that follows the address listens to `hashchange`. */
export function go(tab: string, item?: string | number, replace = false) {
  const next = address(tab, item);
  if (next === location.hash) return;
  if (place().tab !== tab) scrollTo(0, 0);
  // Remembering where a step came from lets a page's own Back button undo it.
  history[replace ? 'replaceState' : 'pushState'](replace ? history.state : { from: location.hash }, '', next);
  dispatchEvent(new Event('hashchange'));
}
