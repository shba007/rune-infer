import { readFileSync } from 'node:fs';
import tailwindcss from '@tailwindcss/vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import { defineConfig, loadEnv } from 'vite-plus';

const logo = `data:image/svg+xml;base64,${readFileSync(new URL('../public/logo.svg', import.meta.url), 'base64')}`;

export default defineConfig(({ command, mode }) => {
  const env = loadEnv(mode, process.cwd(), 'RUNE_MASTER_URL');
  const master = new URL(env.RUNE_MASTER_URL || 'http://127.0.0.1:8081').origin;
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
      host: '127.0.0.1',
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
