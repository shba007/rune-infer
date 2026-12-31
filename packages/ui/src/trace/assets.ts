// Media has to be decoded before it has a shape to draw.
import type { Artifact, Classes, Region } from './artifacts'

export interface Asset {
  /** A picture, or frames of a video, at most 1024 px on a side. */
  frames?: HTMLCanvasElement[]
  /** The source's own size, which region coordinates refer to. */
  size?: [number, number]
  /** What a model marked in a picture, on a clear background. */
  overlay?: HTMLCanvasElement
  /** Loudness over time, from 0 to 1. */
  peaks?: number[]
}

const SIDE = 1024
const PEAKS = 180

function draw(source: CanvasImageSource, width: number, height: number): HTMLCanvasElement {
  const scale = Math.min(1, SIDE / Math.max(width, height))
  const canvas = document.createElement('canvas')
  canvas.width = Math.max(1, Math.round(width * scale))
  canvas.height = Math.max(1, Math.round(height * scale))
  canvas.getContext('2d')?.drawImage(source, 0, 0, canvas.width, canvas.height)
  return canvas
}

async function picture(source: string): Promise<Asset> {
  const image = new Image()
  image.src = source
  await image.decode()
  return {
    frames: [draw(image, image.naturalWidth, image.naturalHeight)],
    size: [image.naturalWidth, image.naturalHeight],
  }
}

/** Told apart by hue; more objects than hues use them again. */
export const HUES = ['#3dd199', '#e88cc4', '#80b5ff', '#edba70', '#b79cff', '#5fd6e8', '#f08c7a', '#c3d96a']

/** Grey values of a picture, at most 1024 px on a side. */
async function greys(source: string) {
  const image = new Image()
  image.src = source
  await image.decode()
  const scale = Math.min(1, SIDE / Math.max(image.naturalWidth, image.naturalHeight))
  const canvas = document.createElement('canvas')
  canvas.width = Math.max(1, Math.round(image.naturalWidth * scale))
  canvas.height = Math.max(1, Math.round(image.naturalHeight * scale))
  const context = canvas.getContext('2d', { willReadFrequently: true })!
  // Class numbers must not be blended into other numbers.
  context.imageSmoothingEnabled = false
  context.drawImage(image, 0, 0, canvas.width, canvas.height)
  return { canvas, context, pixels: context.getImageData(0, 0, canvas.width, canvas.height) }
}

/** Paints each pixel in the colour its grey value stands for. */
async function tint(source: string, color: (grey: number) => string | undefined): Promise<HTMLCanvasElement> {
  const { canvas, context, pixels } = await greys(source)
  const table = Array.from({ length: 256 }, (_, grey) => {
    const hue = color(grey)
    return hue ? [1, 3, 5].map((at) => parseInt(hue.slice(at, at + 2), 16)) : undefined
  })
  const { data } = pixels
  for (let i = 0; i < data.length; i += 4) {
    const paint = table[data[i]]
    if (paint) data.set(paint, i)
    data[i + 3] = paint ? 150 : 0
  }
  context.putImageData(pixels, 0, 0)
  return canvas
}

/** All masks of a picture on one canvas, each in the colour of its place in the list. */
async function masks(regions: Region[]): Promise<HTMLCanvasElement | undefined> {
  let sheet: HTMLCanvasElement | undefined
  for (const [index, region] of regions.entries()) {
    if (!region.mask) continue
    const mask = await tint(region.mask, (grey) => (grey > 127 ? HUES[index % HUES.length] : undefined))
    if (sheet) sheet.getContext('2d')?.drawImage(mask, 0, 0, sheet.width, sheet.height)
    else sheet = mask
  }
  return sheet
}

/** The background keeps the picture's own colours. */
export const classHue = (classes: Classes, id: number) => {
  const index = classes.names.findIndex((item) => item.id === id)
  return index < 0 || classes.names[index].label.toLowerCase() === 'background' ? undefined : HUES[index % HUES.length]
}

async function sound(source: string): Promise<Asset> {
  const bytes = Uint8Array.from(atob(source.slice(source.indexOf(',') + 1)), (char) => char.charCodeAt(0))
  const audio = await new OfflineAudioContext(1, 1, 22_050).decodeAudioData(bytes.buffer)
  const samples = audio.getChannelData(0)
  const size = Math.max(1, Math.floor(samples.length / PEAKS))
  const peaks = Array.from({ length: Math.min(PEAKS, samples.length) }, (_, index) => {
    let peak = 0
    for (let i = index * size; i < (index + 1) * size && i < samples.length; i++)
      peak = Math.max(peak, Math.abs(samples[i]))
    return peak
  })
  const top = Math.max(1e-6, ...peaks)
  return { peaks: peaks.map((peak) => peak / top) }
}

function event(video: HTMLVideoElement, name: string) {
  return new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('timeout')), 5000)
    video.addEventListener(
      name,
      () => {
        clearTimeout(timer)
        resolve()
      },
      { once: true }
    )
    video.addEventListener(
      'error',
      () => {
        clearTimeout(timer)
        reject(new Error('unreadable'))
      },
      { once: true }
    )
  })
}

/** Five frames spread over the clip. */
async function film(source: string): Promise<Asset> {
  const video = document.createElement('video')
  video.muted = true
  video.preload = 'auto'
  video.src = source
  await event(video, 'loadeddata')
  const length = Number.isFinite(video.duration) ? video.duration : 0
  const frames: HTMLCanvasElement[] = []
  for (let index = 0; index < (length ? 5 : 1); index++) {
    if (length) {
      const sought = event(video, 'seeked')
      video.currentTime = (length * (index + 0.5)) / 5
      await sought
    }
    frames.push(draw(video, video.videoWidth, video.videoHeight))
  }
  return { frames, size: [video.videoWidth, video.videoHeight] }
}

/** Decodes each source once. A source that cannot be decoded is left out. */
export async function loadAssets(items: Artifact[]): Promise<Map<string, Asset>> {
  const assets = new Map<string, Asset>()
  await Promise.all(
    items.map(async (item) => {
      if (item.kind !== 'image' && item.kind !== 'audio' && item.kind !== 'video') return
      try {
        const read = item.kind === 'image' ? picture : item.kind === 'audio' ? sound : film
        assets.set(item.source, await read(item.source))
        if (item.kind !== 'image') return
        const overlay = item.classes
          ? await tint(item.classes.source, (grey) => classHue(item.classes!, grey))
          : await masks(item.regions)
        // Kept under the part's own id: the picture itself can be another part too.
        if (overlay) assets.set(item.id, { overlay })
      } catch {
        /* The scene draws a placeholder and the panel keeps its player. */
      }
    })
  )
  return assets
}
