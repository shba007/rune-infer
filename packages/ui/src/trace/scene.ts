// Geometry for the inspector. Every mark stands for a recorded value; what was not
// recorded is dashed and says so.
import type { Artifact } from './artifacts'
import { HUES } from './assets'
import type { Asset } from './assets'
import type { ModelSnapshot, Sample, TokenProbability } from './view'

export type Vec = [number, number, number]
type Rgb = [number, number, number]

const TEAL: Rgb = [0.24, 0.82, 0.6]
const PINK: Rgb = [0.91, 0.55, 0.77]
const SILVER: Rgb = [0.74, 0.8, 0.79]
const AMBER: Rgb = [0.93, 0.73, 0.44]
const BLUE: Rgb = [0.5, 0.71, 1]
const GREY: Rgb = [0.5, 0.52, 0.52]
const WHITE: Rgb = [1, 1, 1]
const PAINTS = HUES.map((hue): Rgb => [1, 3, 5].map((at) => parseInt(hue.slice(at, at + 2), 16) / 255) as Rgb)
const blend = (a: Rgb, b: Rgb, t: number): Rgb => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
]

/** A `detail` label is left out where there is no room for it. */
export interface Label {
  at: Vec
  title: string
  note?: string
  small?: boolean
  detail?: boolean
}
/** A clickable part: a segment in space, a point when both ends match. */
export interface Target {
  id: string
  a: Vec
  b: Vec
  title: string
}
export interface Quad {
  image: HTMLCanvasElement
  corners: [Vec, Vec, Vec, Vec]
  alpha: number
}

export class Scene {
  /** x y z, r g b a, size */
  points: number[] = []
  /** x y z, r g b a; two vertices a segment */
  lines: number[] = []
  /** start, bend, end, r g b, phase speed size */
  flows: number[] = []
  quads: Quad[] = []
  labels: Label[] = []
  targets: Target[] = []

  point(p: Vec, color: Rgb, alpha: number, size: number) {
    this.points.push(...p, ...color, alpha, size)
  }
  line(a: Vec, b: Vec, color: Rgb, alpha: number) {
    this.lines.push(...a, ...color, alpha, ...b, ...color, alpha)
  }
  dashed(a: Vec, b: Vec, color: Rgb, alpha: number, pieces = 14) {
    const at = (t: number): Vec => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
    for (let i = 0; i < pieces; i++) this.line(at(i / pieces), at((i + 0.5) / pieces), color, alpha)
  }
  /** A closed outline through the four corners. */
  outline(corners: Vec[], color: Rgb, alpha: number, dashed = false) {
    corners.forEach((corner, i) => {
      const next = corners[(i + 1) % corners.length]
      if (dashed) this.dashed(corner, next, color, alpha)
      else this.line(corner, next, color, alpha)
    })
  }
  /** A rectangle that stands across the x axis. */
  wall(x: number, halfHeight: number, halfDepth: number, color: Rgb, alpha: number, dashed = false, y = 0) {
    this.outline(
      [
        [x, y + halfHeight, -halfDepth],
        [x, y + halfHeight, halfDepth],
        [x, y - halfHeight, halfDepth],
        [x, y - halfHeight, -halfDepth],
      ],
      color,
      alpha,
      dashed
    )
  }
  /** Particles that travel from one place to another. */
  flow(from: Vec, to: Vec, color: Rgb, count: number, size = 7, speed = 0.22) {
    const bend: Vec = [(from[0] + to[0]) / 2, to[1] * 0.15 + from[1] * 0.85, (from[2] + to[2]) / 2 + 40]
    for (let i = 0; i < count; i++) {
      this.flows.push(...from, ...bend, ...to, ...color, (i + 0.37 * (i % 3)) / count, speed, size)
    }
  }
}

const peak = (values: ArrayLike<number>) => {
  let top = 0
  for (let i = 0; i < values.length; i++) top = Math.max(top, Math.abs(values[i]))
  return top
}
const short = (text: string, length = 26) => (text.length > length ? `${text.slice(0, length - 1)}…` : text)
const plural = (count: number, unit: string, many = `${unit}s`) =>
  `${count.toLocaleString()} ${count === 1 ? unit : many}`
const percent = (value: number) => `${(value * 100).toFixed(value > 0.995 ? 0 : 1)}%`

/** A thick bar from a few close lines and a bright end. */
function bar(scene: Scene, x: number, y: number, z: number, length: number, color: Rgb, alpha: number) {
  for (let offset = -3; offset <= 3; offset += 1.5)
    scene.line([x, y + offset, z], [x + length, y + offset, z], color, alpha * (1 - Math.abs(offset) / 6))
  scene.point([x + length, y, z], color, alpha, 15)
}

interface Drawn {
  note: string
  top: number
  bottom: number
}

function textGlyph(scene: Scene, [x, y, z]: Vec, text: string, probabilities: TokenProbability[]): Drawn {
  const all = text.split(/\s+/).filter(Boolean)
  // Reported tokens carry a probability each; without them the words are drawn.
  const units = probabilities.length
    ? probabilities.map((item) => ({ length: item.token.length, color: blend(AMBER, TEAL, item.probability) }))
    : all.map((word) => ({ length: word.length, color: SILVER }))
  // A few words are drawn large, so that a short prompt is still visible.
  const size = units.length <= 16 ? 2 : 1
  const placed: { left: number; row: number; width: number; color: Rgb }[] = []
  let column = 0
  let row = 0
  for (const unit of units) {
    const width = Math.min(96, 5 * size * Math.max(1, unit.length))
    if (column + width > 200) {
      column = 0
      row++
    }
    if (row > 9) break
    placed.push({ left: column, row, width, color: unit.color })
    column += width + 8 * size
  }
  const line = 17 * size
  const widest = Math.max(0, ...placed.map((item) => item.left + item.width))
  for (const item of placed) {
    const left = x - widest / 2 + item.left
    const top = y + (placed[placed.length - 1].row / 2 - item.row) * line
    for (let offset = -1.6 * size; offset <= 1.6 * size; offset += 1.6) {
      scene.line([left, top + offset, z], [left + item.width, top + offset, z], item.color, offset ? 0.45 : 0.9)
    }
    scene.point([left, top, z], item.color, 0.8, 9 * size)
  }
  const half = Math.max(30, ((placed.length ? placed[placed.length - 1].row + 1 : 1) * line) / 2 + 8)
  const count = probabilities.length ? plural(probabilities.length, 'token') : plural(all.length, 'word')
  return { note: count, top: half, bottom: -half }
}

function scoreGlyph(scene: Scene, [x, y, z]: Vec, items: { label: string; score: number }[]): Drawn {
  const ranked = [...items].sort((a, b) => b.score - a.score).slice(0, 6)
  const top = Math.max(1e-9, peak(ranked.map((item) => item.score)))
  ranked.forEach((item, index) => {
    const row = y + (ranked.length - 1) * 16 - index * 32
    const length = (170 * Math.abs(item.score)) / top
    scene.dashed([x - 60, row, z], [x + 110, row, z], GREY, 0.25)
    bar(scene, x - 60, row, z, length, index ? PINK : TEAL, index ? 0.7 : 1)
    const figure = item.score >= 0 && item.score <= 1 ? percent(item.score) : item.score.toPrecision(3)
    scene.labels.push({ at: [x - 130, row, z], title: `${short(item.label, 14)} · ${figure}`, small: true })
  })
  const half = ranked.length * 16 + 14
  return {
    note: items.length > ranked.length ? `top ${ranked.length} of ${items.length}` : `${items.length} scored`,
    top: half,
    bottom: -half,
  }
}

function vectorGlyph(scene: Scene, [x, y, z]: Vec, values: number[]): Drawn {
  const shown = Math.min(400, values.length)
  const columns = Math.ceil(Math.sqrt(shown))
  const step = 180 / columns
  const top = peak(values) || 1
  for (let i = 0; i < shown; i++) {
    const value = values[Math.floor((i * values.length) / shown)]
    const px = x - 90 + (i % columns) * step
    const py = y + 90 - Math.floor(i / columns) * step
    const reach = (80 * value) / top
    const color = value < 0 ? PINK : TEAL
    scene.line([px, py, z], [px, py, z + reach], color, 0.45)
    scene.point([px, py, z + reach], color, 0.35 + (0.65 * Math.abs(value)) / top, 9)
  }
  return { note: `${values.length.toLocaleString()} dimensions`, top: 108, bottom: -104 }
}

function plate(
  scene: Scene,
  [x, y, z]: Vec,
  width: number,
  height: number,
  image: HTMLCanvasElement | undefined,
  alpha = 0.95
) {
  const corners: [Vec, Vec, Vec, Vec] = [
    [x - width / 2, y + height / 2, z],
    [x + width / 2, y + height / 2, z],
    [x + width / 2, y - height / 2, z],
    [x - width / 2, y - height / 2, z],
  ]
  if (image) scene.quads.push({ image, corners, alpha })
  scene.outline(corners, SILVER, image ? 0.5 : 0.35, !image)
}

const fit = (size: [number, number] | undefined, width: number, height: number): [number, number] => {
  if (!size) return [width, height]
  const scale = Math.min(width / size[0], height / size[1])
  return [size[0] * scale, size[1] * scale]
}

function imageGlyph(
  scene: Scene,
  at: Vec,
  item: Extract<Artifact, { kind: 'image' }>,
  asset: Asset | undefined,
  overlay: HTMLCanvasElement | undefined
): Drawn {
  const source = item.size ?? asset?.size
  const [width, height] = fit(source, 250, 190)
  plate(scene, at, width, height, asset?.frames?.[0])
  // What was marked floats between the picture and the boxes.
  if (overlay) plate(scene, [at[0], at[1], at[2] + 14], width, height, overlay, 1)
  if (source) {
    const place = (px: number, py: number): Vec => [
      at[0] - width / 2 + (px / source[0]) * width,
      at[1] + height / 2 - (py / source[1]) * height,
      at[2] + 26,
    ]
    item.regions.slice(0, 40).forEach((region, index) => {
      const color = region.mask ? PAINTS[index % PAINTS.length] : TEAL
      const corners =
        region.corners?.length === 4
          ? region.corners.map((corner) => place(corner.x, corner.y))
          : [
              place(region.x, region.y),
              place(region.x + region.width, region.y),
              place(region.x + region.width, region.y + region.height),
              place(region.x, region.y + region.height),
            ]
      scene.outline(corners, color, 0.95)
      for (const corner of corners) scene.line(corner, [corner[0], corner[1], at[2]], color, 0.3)
      for (const point of region.points ?? []) scene.point(place(point.x, point.y), AMBER, 0.9, 8)
      if (index < 5) scene.labels.push({ at: corners[0], title: short(region.label, 22), small: true, detail: true })
    })
  }
  const note = item.regions.length
    ? plural(item.regions.length, 'region')
    : item.classes
      ? plural(item.classes.names.length, 'class', 'classes')
      : source
        ? `${source[0]} × ${source[1]}`
        : 'decoding…'
  return { note, top: height / 2 + 26, bottom: -height / 2 - 26 }
}

function audioGlyph(scene: Scene, [x, y, z]: Vec, asset: Asset | undefined): Drawn {
  const peaks = asset?.peaks
  if (!peaks) scene.dashed([x - 110, y, z], [x + 110, y, z], SILVER, 0.6)
  peaks?.forEach((value, index) => {
    const px = x - 110 + (index * 220) / peaks.length
    const reach = Math.max(1, value * 72)
    const color = blend(PINK, TEAL, value)
    scene.line([px, y - reach, z], [px, y + reach, z], color, 0.8)
    scene.point([px, y + reach, z], color, 0.6, 6)
    scene.point([px, y - reach, z], color, 0.6, 6)
  })
  return { note: peaks ? 'waveform' : 'audio', top: 96, bottom: -96 }
}

function videoGlyph(scene: Scene, at: Vec, asset: Asset | undefined): Drawn {
  const [width, height] = fit(asset?.size, 220, 160)
  const frames = asset?.frames ?? [undefined]
  frames.forEach((frame, index) => {
    const back = frames.length - 1 - index
    plate(
      scene,
      [at[0] - back * 14, at[1] + back * 9, at[2] - back * 46],
      width,
      height,
      frame,
      index === frames.length - 1 ? 0.95 : 0.55
    )
  })
  return {
    note: asset?.frames ? `${frames.length} frames shown` : 'video',
    top: height / 2 + 60,
    bottom: -height / 2 - 14,
  }
}

function spanGlyph(scene: Scene, [x, y, z]: Vec, item: Extract<Artifact, { kind: 'spans' }>): Drawn {
  const tracks = [...new Set(item.spans.map((span) => span.track))].slice(0, 6)
  const colors = [TEAL, PINK, BLUE, AMBER, SILVER, WHITE]
  tracks.forEach((track, row) => {
    const py = y + (tracks.length - 1) * 17 - row * 34
    scene.line([x - 110, py, z], [x + 110, py, z], GREY, 0.35)
    if (tracks.length > 1) scene.labels.push({ at: [x - 140, py, z], title: short(track, 10), small: true })
    for (const span of item.spans.filter((span) => span.track === track)) {
      const from = x - 110 + (220 * span.start) / item.duration
      const to = Math.max(from + 2, x - 110 + (220 * span.end) / item.duration)
      for (let offset = -8; offset <= 8; offset += 2)
        scene.line([from, py + offset, z + 8], [to, py + offset, z + 8], colors[row], 0.5)
      scene.point([from, py, z + 8], colors[row], 0.9, 10)
    }
  })
  const half = Math.max(1, tracks.length) * 17 + 14
  return { note: `${item.spans.length} segments · ${item.duration.toFixed(1)} s`, top: half, bottom: -half }
}

function fieldGlyph(scene: Scene, [x, y, z]: Vec, item: Extract<Artifact, { kind: 'field' }>): Drawn {
  const [width, height] = fit([item.columns, item.rows], 230, 180)
  const across = Math.min(110, item.columns)
  const down = Math.min(86, item.rows)
  const range = item.max - item.min || 1
  for (let row = 0; row < down; row++) {
    for (let column = 0; column < across; column++) {
      const value =
        item.values[Math.floor((row * item.rows) / down) * item.columns + Math.floor((column * item.columns) / across)]
      const t = (value - item.min) / range
      scene.point(
        [x - width / 2 + (column * width) / across, y + height / 2 - (row * height) / down, z + t * 90],
        blend(PINK, TEAL, t),
        0.8,
        4.5
      )
    }
  }
  return { note: `${item.columns} × ${item.rows} values`, top: height / 2 + 18, bottom: -height / 2 - 18 }
}

function meshGlyph(scene: Scene, [x, y, z]: Vec, item: Extract<Artifact, { kind: 'mesh' }>): Drawn {
  const low = [Infinity, Infinity, Infinity]
  const high = [-Infinity, -Infinity, -Infinity]
  item.vertices.forEach((value, i) => {
    low[i % 3] = Math.min(low[i % 3], value)
    high[i % 3] = Math.max(high[i % 3], value)
  })
  const scale = 210 / Math.max(1e-9, high[0] - low[0], high[1] - low[1], high[2] - low[2])
  const place = (i: number): Vec => [
    x + (item.vertices[i * 3] - (low[0] + high[0]) / 2) * scale,
    y + (item.vertices[i * 3 + 1] - (low[1] + high[1]) / 2) * scale,
    z + (item.vertices[i * 3 + 2] - (low[2] + high[2]) / 2) * scale,
  ]
  for (let i = 0; i < item.edges.length; i += 2) scene.line(place(item.edges[i]), place(item.edges[i + 1]), SILVER, 0.3)
  const count = item.vertices.length / 3
  const every = Math.max(1, Math.floor(count / 3000))
  for (let i = 0; i < count; i += every) scene.point(place(i), TEAL, 0.55, 4)
  return { note: `${count.toLocaleString()} vertices · ${item.faces.toLocaleString()} faces`, top: 118, bottom: -118 }
}

function glyph(
  scene: Scene,
  at: Vec,
  item: Artifact,
  assets: Map<string, Asset>,
  probabilities: TokenProbability[]
): Drawn {
  switch (item.kind) {
    case 'text':
      return textGlyph(scene, at, item.text, item.title === 'Reply' ? probabilities : [])
    case 'scores':
      return scoreGlyph(scene, at, item.items)
    case 'vector':
      return vectorGlyph(scene, at, item.values)
    case 'image':
      return imageGlyph(scene, at, item, assets.get(item.source), assets.get(item.id)?.overlay)
    case 'audio':
      return audioGlyph(scene, at, assets.get(item.source))
    case 'video':
      return videoGlyph(scene, at, assets.get(item.source))
    case 'spans':
      return spanGlyph(scene, at, item)
    case 'field':
      return fieldGlyph(scene, at, item)
    case 'mesh':
      return meshGlyph(scene, at, item)
  }
}

/** Recorded values as a grid of lights on a wall across the x axis. */
function lights(scene: Scene, x: number, values: number[], highest: number, strong = false, scale = 1) {
  values.slice(0, 16).forEach((value, i) => {
    const strength = Math.abs(value) / (highest || 1)
    scene.point(
      [x, (62 - Math.floor(i / 4) * 41) * scale, (-51 + (i % 4) * 34) * scale],
      value < 0 ? PINK : TEAL,
      (strong ? 0.5 + 0.5 * strength : 0.12 + 0.5 * strength) * scale,
      ((strong ? 11 : 7) + 14 * Math.sqrt(strength)) * scale
    )
  })
}

export interface ModelScene {
  items: Artifact[]
  assets: Map<string, Asset>
  probabilities: TokenProbability[]
  snapshot?: ModelSnapshot
  selected?: number
  name: string
  /** What is known about one side when there is nothing captured to draw. */
  input: string
  output: string
  /** A narrow screen puts inputs above the model and outputs below it. */
  stacked?: boolean
}

export function modelScene(view: ModelScene): Scene {
  const scene = new Scene()
  const { snapshot } = view
  const count = snapshot?.layer_count ?? 0
  const gap = count > 1 ? Math.max(7, Math.min(34, 640 / (count - 1))) : 0
  const end = snapshot ? ((count - 1) * gap) / 2 : 30
  const entry = -end - 90
  const exit = end + 90
  const encoder = snapshot?.encoder
  // The encoder stands before the embedding, in tighter steps than the decoder.
  const pace = encoder ? Math.min(12, 170 / encoder.layers.length) : 0
  const lens = encoder ? entry - 80 - (encoder.layers.length - 1) * pace : entry

  if (snapshot) {
    const observed = new Map(snapshot.layers.map((layer) => [layer.layer, layer]))
    const highest = Math.max(1e-9, ...snapshot.layers.map((layer) => peak(layer.activation?.values ?? [])))
    for (let layer = 1; layer <= count; layer++) {
      const x = -end + (layer - 1) * gap
      const item = observed.get(layer)
      if (!item) {
        scene.wall(x, 95, 82, GREY, 0.28, true)
        continue
      }
      const chosen = view.selected === layer
      scene.wall(x, chosen ? 108 : 95, chosen ? 94 : 82, chosen ? TEAL : PINK, chosen ? 1 : 0.3)
      if (chosen) scene.wall(x + 1.5, 108, 94, TEAL, 0.7)
      // The layer's own feed-forward sample, lit by its value.
      lights(scene, x, item.activation?.values ?? [], highest, chosen)
      scene.targets.push({
        id: `layer:${layer}`,
        a: [x, chosen ? 108 : 95, 0],
        b: [x, chosen ? -108 : -95, 0],
        title: `Decoder layer ${layer}`,
      })
    }
    const { embedding, head, norm } = snapshot
    scene.wall(entry, 95, 82, embedding ? BLUE : GREY, embedding ? 0.6 : 0.4, !embedding)
    lights(scene, entry, embedding?.values ?? [], peak(embedding?.values ?? []), true)
    scene.wall(exit, 95, 82, AMBER, head ? 0.7 : 0.45, !head)
    if (head) {
      // One bar for each of the likeliest tokens.
      head.tokens
        .slice(0, 8)
        .forEach((token, i) =>
          bar(
            scene,
            exit,
            70 - i * 20,
            0,
            4 + 56 * token.probability,
            blend(AMBER, TEAL, token.probability),
            i ? 0.6 : 1
          )
        )
    } else lights(scene, exit, norm?.values ?? [], peak(norm?.values ?? []), true)
    scene.labels.push(
      {
        at: [entry, 128, 0],
        title: 'Embedding',
        note: embedding ? `${embedding.values.length} of ${embedding.width.toLocaleString()} values` : 'not recorded',
        small: true,
      },
      { at: [0, 148, 0], title: 'Decoder', note: `${snapshot.layers.length} of ${count} layers recorded` },
      {
        at: [exit, 128, 0],
        title: 'Output head',
        note: head
          ? `${short(head.tokens[0].text.trim() || '␣', 12)} · ${percent(head.tokens[0].probability)}`
          : 'not recorded',
        small: true,
      }
    )
    scene.flow([entry, 0, 0], [exit, 0, 0], SILVER, 36, 9, 0.16)
    if (embedding)
      scene.targets.push({ id: 'whole:embedding', a: [entry, 95, 0], b: [entry, -95, 0], title: 'Embedding' })
    if (head) scene.targets.push({ id: 'whole:head', a: [exit, 95, 0], b: [exit, -95, 0], title: 'Output head' })
    if (encoder) {
      encoder.layers.forEach((layer, i) => {
        scene.wall(lens + i * pace, 60, 56, BLUE, 0.22)
        lights(scene, lens + i * pace, layer.strengths, peak(layer.strengths), false, 0.6)
      })
      const middle = (lens + entry - 80) / 2
      scene.labels.push({
        at: [middle, -135, 0],
        title: 'Media encoder',
        note: `${plural(encoder.layers.length, 'layer')} · ${plural(encoder.patches, 'patch', 'patches')}`,
        small: true,
      })
      scene.targets.push({ id: 'whole:encoder', a: [lens, 0, 0], b: [entry - 80, 0, 0], title: 'Media encoder' })
      scene.flow([entry - 80, 0, 0], [entry, 0, 0], BLUE, 10)
    }
  } else {
    // A plain core: nothing inside the model was recorded.
    for (let i = 0; i < 520; i++) {
      const y = 1 - (2 * (i + 0.5)) / 520
      const radius = Math.sqrt(1 - y * y)
      const turn = i * 2.39996
      scene.point(
        [Math.cos(turn) * radius * 86, y * 86, Math.sin(turn) * radius * 86],
        blend(PINK, BLUE, (y + 1) / 2),
        0.5,
        6
      )
    }
    for (const tilt of [-0.5, 0.5]) {
      let before: Vec | undefined
      for (let i = 0; i <= 64; i++) {
        const turn = (i / 64) * Math.PI * 2
        const point: Vec = [Math.cos(turn) * 120, Math.sin(turn) * 120 * tilt, Math.sin(turn) * 90]
        if (before) scene.line(before, point, SILVER, 0.22)
        before = point
      }
    }
    scene.labels.push({ at: [0, 148, 0], title: short(view.name, 34), note: 'layers not recorded' })
  }

  for (const role of ['input', 'output'] as const) {
    const side = role === 'input' ? -1 : 1
    const color = role === 'input' ? BLUE : TEAL
    const all = view.items.filter((item) => item.role === role)
    // Beside the model there is room for two columns, on a narrow screen for a few parts.
    const items = all.slice(0, view.stacked ? 3 : 6)
    const rest = all.length - items.length
    const drawn: { item: Artifact; scene: Scene; drawn: Drawn }[] = items.map((item) => {
      const part = new Scene()
      return { item, scene: part, drawn: glyph(part, [0, 0, 0], item, view.assets, view.probabilities) }
    })
    // Media goes through its encoder first; text goes straight to the embedding.
    const port = (item?: Artifact): Vec => {
      const media = role === 'input' && encoder && item && item.kind !== 'text'
      if (view.stacked) return media ? [(lens + entry - 80) / 2, 60, 0] : [0, -side * 95, 0]
      return media ? [lens, 0, 0] : snapshot ? [side < 0 ? entry : exit, 0, 0] : [side * 90, 0, 0]
    }
    const start = side < 0 && encoder ? -lens : snapshot ? end + 90 : 90
    const join = (x: number, y: number, half: number, item?: Artifact) => {
      const near: Vec = view.stacked ? [0, y + side * half, 0] : [x - side * 125, y, 0]
      if (role === 'input') scene.flow(near, port(item), color, 14)
      else scene.flow(port(item), near, color, 14)
    }
    // Parts beside the model form columns; above or below it they follow each other away from it.
    const columns =
      view.stacked || drawn.length <= 3
        ? [drawn]
        : [drawn.slice(0, Math.ceil(drawn.length / 2)), drawn.slice(Math.ceil(drawn.length / 2))]
    columns.forEach((column, index) => {
      const height = column.reduce((sum, part) => sum + part.drawn.top - part.drawn.bottom + 64, -64)
      const x = view.stacked ? 0 : side * (start + 190 + index * 320)
      let top = view.stacked ? (side < 0 ? 215 + height : -215) : height / 2
      for (const part of column) {
        const y = top - part.drawn.top
        merge(scene, part.scene, x, y)
        scene.labels.push({ at: [x, y + part.drawn.top + 22, 0], title: part.item.title, note: part.drawn.note })
        scene.targets.push({
          id: part.item.id,
          a: [x - 60, y, 0],
          b: [x + 60, y, 0],
          title: `${part.item.title}: show details`,
        })
        join(x, y, part.drawn.top, part.item)
        top -= part.drawn.top - part.drawn.bottom + 64
      }
      if (rest && index === columns.length - 1) {
        scene.labels.push({
          at: [x, view.stacked && side < 0 ? 215 + height + 60 : top + 34, 0],
          title: `${rest} more in the list`,
          small: true,
        })
      }
    })
    if (!drawn.length) {
      const x = view.stacked ? 0 : side * (start + 190)
      const y = view.stacked ? -side * -245 : 0
      scene.outline(
        [
          [x - 90, y + 50, 0],
          [x + 90, y + 50, 0],
          [x + 90, y - 50, 0],
          [x - 90, y - 50, 0],
        ],
        GREY,
        0.45,
        true
      )
      scene.labels.push({
        at: [x, y, 0],
        title: role === 'input' ? 'Input' : 'Output',
        note: role === 'input' ? view.input : view.output,
      })
      join(x, y, 50)
    }
  }
  return scene
}

/** Moves a part drawn around the origin into place. */
function merge(into: Scene, part: Scene, x: number, y: number) {
  const move = (values: number[], stride: number, points: number[]) => {
    for (let i = 0; i < values.length; i++) {
      const offset = i % stride
      points.push(values[i] + (offset === 0 ? x : offset === 1 ? y : 0))
    }
  }
  move(part.points, 8, into.points)
  move(part.lines, 7, into.lines)
  const shift = ([px, py, pz]: Vec): Vec => [px + x, py + y, pz]
  for (const quad of part.quads) into.quads.push({ ...quad, corners: quad.corners.map(shift) as Quad['corners'] })
  for (const label of part.labels) into.labels.push({ ...label, at: shift(label.at) })
}

export interface LayerScene {
  layer: ModelSnapshot['layers'][number]
  /** The chosen attention value. */
  head: number
  feature: number
  expert: number
  weight: number
}

export function layerScene({ layer, head, feature, expert, weight }: LayerScene): Scene {
  const scene = new Scene()
  const { attention, activation, matrix } = layer
  const experts = layer.expert_ids ?? []
  const parts = [
    'attention',
    ...(matrix ? ['router'] : []),
    ...(experts.length ? ['experts'] : []),
    ...(activation ? ['activation'] : []),
  ]
  const at = (name: string) => (parts.indexOf(name) - (parts.length - 1) / 2) * 230
  const caption = (x: number, title: string, note: string) =>
    scene.labels.push({ at: [x, -135, 0], title, note }, { at: [x, -170, 0], title: '' })

  /** A wall with one light for each value, every one of them clickable. */
  const sheet = (x: number, { values, width }: Sample, color: Rgb, title: string, kind: string, chosen: number) => {
    const top = peak(values) || 1
    const columns = Math.min(8, values.length)
    const rows = Math.ceil(values.length / columns)
    const step = Math.min(46, 170 / Math.max(1, rows - 1))
    scene.wall(x, 100, 110, color, 0.6)
    values.forEach((value, i) => {
      const p: Vec = [
        x,
        ((rows - 1) / 2 - Math.floor(i / columns)) * step,
        -92 + ((i % columns) * 184) / Math.max(1, columns - 1),
      ]
      const strength = Math.abs(value) / top
      scene.point(p, value < 0 ? PINK : TEAL, 0.2 + 0.8 * strength, 8 + Math.min(22, step * 0.6) * Math.sqrt(strength))
      if (i === chosen) scene.point(p, WHITE, 0.9, 15)
      scene.targets.push({ id: `${kind}:${i}`, a: p, b: p, title: `${title} ${i}: ${value.toPrecision(3)}` })
    })
    caption(x, title, `${values.length} of ${width.toLocaleString()} values`)
  }

  if (attention) sheet(at('attention'), attention, AMBER, 'Attention', 'attention', head)
  else {
    scene.wall(at('attention'), 90, 90, GREY, 0.45, true)
    caption(at('attention'), 'Attention', 'not recorded')
  }

  if (matrix) {
    const x = at('router')
    const top = peak(matrix.values) || 1
    scene.wall(x, 90, 110, PINK, 0.65)
    matrix.values.forEach((value, i) => {
      const p: Vec = [
        x,
        63 - (Math.floor(i / matrix.columns) * 126) / Math.max(1, matrix.rows - 1),
        -92 + ((i % matrix.columns) * 184) / Math.max(1, matrix.columns - 1),
      ]
      const strength = Math.abs(value) / top
      scene.point(p, value < 0 ? PINK : TEAL, 0.25 + 0.75 * strength, 12 + 22 * Math.sqrt(strength))
      if (i === weight) scene.point(p, WHITE, 0.9, 17)
      scene.targets.push({ id: `weight:${i}`, a: p, b: p, title: `Router weight ${value.toPrecision(3)}` })
    })
    caption(x, 'Router', `${matrix.rows} × ${matrix.columns} weight sample`)
  }

  if (experts.length) {
    const x = at('experts')
    const weights = layer.expert_weights ?? experts.map(() => 1)
    const top = peak(weights) || 1
    const step = Math.min(34, 210 / experts.length)
    experts.forEach((id, i) => {
      const y = ((experts.length - 1) / 2 - i) * step
      const strength = Math.abs(weights[i] ?? 0) / top
      const chosen = i === expert
      const color = chosen ? TEAL : PINK
      scene.wall(x, step * 0.36, 40 + 40 * strength, color, chosen ? 1 : 0.4 + 0.4 * strength, false, y)
      for (let z = -36; z <= 36; z += 12) scene.point([x, y, z], color, 0.2 + 0.6 * strength, 10 + 8 * strength)
      scene.labels.push({ at: [x, y, 56 + 40 * strength], title: String(id), small: true })
      scene.targets.push({ id: `expert:${i}`, a: [x, y, -40], b: [x, y, 40], title: `Expert ${id}` })
      // More weight, more particles.
      const share = 2 + Math.round(9 * strength)
      scene.flow([at(matrix ? 'router' : 'attention') + 6, 0, 0], [x - 6, y, 0], color, share, 6)
      if (activation) scene.flow([x + 6, y, 0], [at('activation') - 6, 0, 0], color, share, 6)
    })
    caption(x, 'Experts', `${experts.length} routed`)
  }

  if (activation) sheet(at('activation'), activation, BLUE, 'Feed-forward', 'feature', feature)

  for (let i = 1; i < parts.length; i++) {
    if (parts[i] === 'experts' || parts[i - 1] === 'experts') continue
    scene.flow([at(parts[i - 1]), 0, 0], [at(parts[i]), 0, 0], SILVER, 10)
  }
  scene.flow([at('attention') - 150, 0, 0], [at('attention'), 0, 0], BLUE, 8)
  return scene
}
