import tailwindcss from '@tailwindcss/vite'
import vue from '@vitejs/plugin-vue'
import { defineConfig, loadEnv } from 'vite-plus'

export default defineConfig(({ mode }) => {
  // In development the pages come from here and the calls from a running worker.
  const env = loadEnv(mode, '../..', 'RUNE_WORKER_')
  const worker = `http://${env.RUNE_WORKER_HOST}:${env.RUNE_WORKER_PORT}`
  const proxy = { target: worker, changeOrigin: false }
  return {
    plugins: [vue(), tailwindcss()],
    server: { proxy: { '/dashboard/api': proxy, '/health': proxy } },
  }
})
