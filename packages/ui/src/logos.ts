import { family } from './families'

const files = import.meta.glob<string>('../../../public/icons/models/*.svg', {
  eager: true,
  query: '?url',
  import: 'default',
})
const urls = new Map(Object.entries(files).map(([path, url]) => [/([^/]+)\.svg$/.exec(path)![1], url]))

const HEXAGON = `data:image/svg+xml,${encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="2" stroke-linejoin="round"><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/></svg>')}`

export const logoStyle = (model: string) => ({ '--logo': `url("${urls.get(family(model) ?? '') ?? HEXAGON}")` })
