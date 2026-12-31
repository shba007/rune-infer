// Vite resolves these. The package has no Vite of its own.
declare module '*.svg?url' {
  const url: string
  export default url
}
interface ImportMeta {
  glob<T>(pattern: string, options: { eager: true; query: string; import: string }): Record<string, T>
}
