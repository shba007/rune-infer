import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { parseEnv } from 'node:util';
import tailwindcss from '@tailwindcss/vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import { defineConfig, loadEnv } from 'vite-plus';

const logo = `data:image/svg+xml;base64,${readFileSync(new URL('../public/logo.svg', import.meta.url), 'base64')}`;

const names = ['RUNE_MASTER_URL', 'RUNE_MASTER_HOST', 'RUNE_MASTER_PORT'];

function developmentMaster(mode: string) {
  const root = new URL('../', import.meta.url);
  const env = {
    ...parseEnv(readFileSync(new URL('.env.example', root), 'utf8')),
    ...loadEnv(mode, fileURLToPath(root), names),
    ...loadEnv(mode, process.cwd(), names),
  };
  const url = new URL(env.RUNE_MASTER_URL || `http://${env.RUNE_MASTER_HOST}:${env.RUNE_MASTER_PORT}`);
  return { host: env.RUNE_MASTER_HOST, origin: url.origin };
}

export default defineConfig(({ command, mode }) => {
  // Only the dev server needs an address. A build uses the page's own origin.
  const { host, origin: master } = command === 'serve' ? developmentMaster(mode) : { host: undefined, origin: '' };
  return {
    define: { 'import.meta.env.VITE_RUNE_MASTER_URL': JSON.stringify(master) },
    base: '/dashboard/',
    // Inject scoped component styles into the activity shadow root during development.
    plugins: [
      tailwindcss(),
      svelte({ emitCss: command === 'build' }),
      { name: 'favicon', transformIndexHtml: (html: string) => html.replace('%LOGO%', logo) },
    ],
    server: {
      host,
      proxy: {
        '/dashboard/api/': { target: master, changeOrigin: false },
        '/dashboard/model-icon/': { target: master, changeOrigin: false },
      },
    },
    build: {
      cssCodeSplit: false,
      rolldownOptions: {
        output: {
          entryFileNames: 'activity.js',
          assetFileNames: 'activity[extname]',
        },
      },
    },
  };
});
