import { defineConfig } from 'vite-plus'

const ignorePatterns = ['**/.nuxt/**', '**/.output/**', '**/dist/**', 'packages/ui/src/generated/**']

export default defineConfig({
  lint: { ignorePatterns, plugins: ['typescript', 'unicorn', 'oxc', 'vue'] },
  fmt: {
    printWidth: 120,
    semi: false,
    singleQuote: true,
    trailingComma: 'es5',
    bracketSameLine: true,
    ignorePatterns: [...ignorePatterns, '**/bun.lock'],
  },
})
