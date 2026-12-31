import { readFileSync } from 'node:fs'
import tailwindcss from '@tailwindcss/vite'

// The release tooling keeps the version in one place.
const manifest = readFileSync(new URL('../../Cargo.toml', import.meta.url), 'utf8')
const version = /^version = "(.+)"/m.exec(manifest)![1]!

// The one drawing of the logo, inlined so that it needs no request of its own.
const logo = readFileSync(new URL('../../public/logo.svg', import.meta.url), 'base64')

export default defineNuxtConfig({
  compatibilityDate: '2025-07-15',
  telemetry: false,
  // The dashboard only shows what it reads after sign-in, so there is nothing to render on the server.
  ssr: false,
  spaLoadingTemplate: false,
  app: {
    head: {
      title: 'Rune Infer',
      htmlAttrs: { lang: 'en' },
      link: [{ rel: 'icon', type: 'image/svg+xml', href: `data:image/svg+xml;base64,${logo}` }],
    },
  },
  // The dashboard was here before it moved to the root. The browser keeps the part after `#`.
  routeRules: { '/dashboard': { redirect: '/' } },
  css: ['rune-infer-ui/style.css'],
  typescript: { tsConfig: { compilerOptions: { noUncheckedIndexedAccess: false } } },
  vite: { plugins: [tailwindcss()] },
  nitro: {
    preset: 'node-server',
    experimental: { websocket: true },
    replace: { 'process.env.RUNE_VERSION': JSON.stringify(version) },
  },
})
