import { routes, scrollBehavior } from 'rune-infer-ui'
import type { RouterConfig } from 'nuxt/schema'

export default { routes: () => routes, scrollBehavior } satisfies RouterConfig
