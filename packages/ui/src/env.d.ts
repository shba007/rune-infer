// Vite resolves these. The package has no Vite of its own.
interface ImportMeta {
  glob<T>(pattern: string, options: { eager: true; query: string; import: string }): Record<string, T>
}
