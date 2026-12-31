import { readFileSync } from 'node:fs'
import tailwindcss from '@tailwindcss/vite'
import { icons } from './app/icons'

// The release tooling keeps the version in one place.
const manifest = readFileSync(new URL('../../Cargo.toml', import.meta.url), 'utf8')
const version = /^version = "(.+)"/m.exec(manifest)![1]!

// The one drawing of the logo, inlined so that it needs no request of its own.
const logo = readFileSync(new URL('../../public/logo.svg', import.meta.url), 'base64')

export default defineNuxtConfig({
  compatibilityDate: '2025-07-15',
  modules: [
    // Outside a build the service worker's registration has no module to load.
    ...(process.env.VITEST ? [] : ['@vite-pwa/nuxt']),
    '@nuxt/icon',
    '@nuxt/fonts',
    '@nuxt/image',
    '@nuxt/a11y',
    '@nuxt/hints',
    '@nuxt/test-utils/module',
  ],
  // The icons are built into the pages, so none is ever fetched from the Iconify service.
  icon: {
    mode: 'svg',
    fallbackToApi: false,
    serverBundle: false,
    clientBundle: { icons: Object.values(icons).map((name) => `lucide:${name}`) },
  },
  // Downloads the fonts that the styles name when building, and serves them from the master.
  fonts: {
    processCSSVariables: true,
    defaults: { weights: ['400 700'], styles: ['normal'] },
    // The monospace stack stays with what the computer has.
    families: [{ name: 'Cascadia Code', provider: 'none' }],
  },
  // The master serves no pictures to resize, so it needs no image server.
  image: { provider: 'none' },
  telemetry: false,
  // The dashboard only shows what it reads after sign-in, so there is nothing to render on the server.
  ssr: false,
  spaLoadingTemplate: false,
  app: {
    head: {
      title: 'Rune Infer',
      htmlAttrs: { lang: 'en' },
      link: [
        { rel: 'icon', href: '/favicon.ico', sizes: '48x48' },
        { rel: 'icon', type: 'image/svg+xml', href: `data:image/svg+xml;base64,${logo}` },
        { rel: 'apple-touch-icon', href: '/apple-touch-icon.png' },
      ],
      meta: [{ name: 'theme-color', content: '#0b0b0f' }],
    },
  },
  // Makes the dashboard installable. It only shows live data, so the service worker keeps the built files
  // and nothing else: pages and every call to the gateway still go to the network.
  pwa: {
    registerType: 'autoUpdate',
    manifest: {
      id: '/',
      name: 'Rune Infer',
      short_name: 'Rune Infer',
      description: 'Dashboard of the Rune Infer master',
      start_url: '/',
      display: 'standalone',
      theme_color: '#0b0b0f',
      background_color: '#0b0b0f',
      icons: [192, 512].flatMap((size) => [
        { src: `/pwa/icon-${size}.png`, sizes: `${size}x${size}`, type: 'image/png', purpose: 'any' as const },
        {
          src: `/pwa/icon-maskable-${size}.png`,
          sizes: `${size}x${size}`,
          type: 'image/png',
          purpose: 'maskable' as const,
        },
      ]),
    },
    generateSW: { globPatterns: ['**/*.{js,css,png,ico,svg,woff2}'], navigateFallback: null },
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
