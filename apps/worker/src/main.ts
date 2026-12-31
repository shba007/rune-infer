import { routes, RuneApp, scrollBehavior, workerClient } from 'rune-infer-ui'
import 'rune-infer-ui/style.css'
import { createApp } from 'vue'
import { createRouter, createWebHistory } from 'vue-router'
import { desktopClient, isTauri } from './desktop'

// A worker has one machine and keeps no request history.
const pages = routes.filter(({ name }) => name !== 'api' && name !== 'workers')
const router = createRouter({ history: createWebHistory(), routes: pages, scrollBehavior })

const transport = isTauri() ? desktopClient() : Promise.resolve(undefined)
void transport.then((client) =>
  createApp(RuneApp, { client: workerClient(client) })
    .use(router)
    .mount('#app')
)
