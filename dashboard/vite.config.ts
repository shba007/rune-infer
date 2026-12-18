import tailwindcss from '@tailwindcss/vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [tailwindcss(), svelte()],
  build: {
    lib: { entry: 'src/main.ts', formats: ['iife'], name: 'RuneActivity', fileName: () => 'activity.js' },
    outDir: '../src/master/assets',
    emptyOutDir: false,
  },
});
