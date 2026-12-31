// A small WebGL2 renderer for the inspector: glowing points, lines, moving
// particles and textured plates, seen by an orbit camera.
import type { Quad, Scene, Vec } from './scene'

export interface Camera {
  yaw: number
  pitch: number
  zoom: number
}

const HEADER = `#version 300 es
precision highp float;
uniform mat4 view;
uniform float reveal;
uniform float focal;
out vec4 tint;
`
const PLACE = 'gl_Position = view * vec4(p * mix(.84, 1.0, reveal), 1.0);'
const SPRITE = `#version 300 es
precision mediump float;
in vec4 tint;
out vec4 color;
void main() {
  float d = length(gl_PointCoord - .5) * 2.0;
  float core = smoothstep(.52, .34, d);
  float glow = pow(max(0.0, 1.0 - d), 2.0) * .6;
  color = vec4(tint.rgb, tint.a * max(core, glow));
}`
const FLAT = `#version 300 es
precision mediump float;
in vec4 tint;
out vec4 color;
void main() { color = tint; }`

const SOURCES = {
  points: [
    `${HEADER}
in vec3 position; in vec4 paint; in float size;
void main() {
  vec3 p = position;
  ${PLACE}
  gl_PointSize = clamp(size * focal / gl_Position.w, 2.0, 120.0);
  tint = vec4(paint.rgb, paint.a * reveal);
}`,
    SPRITE,
  ],
  lines: [
    `${HEADER}
in vec3 position; in vec4 paint;
void main() {
  vec3 p = position;
  ${PLACE}
  tint = vec4(paint.rgb, paint.a * reveal);
}`,
    FLAT,
  ],
  flows: [
    `${HEADER}
in vec3 from; in vec3 bend; in vec3 to; in vec3 paint; in vec3 timing;
uniform float time;
void main() {
  float t = fract(timing.x + time * timing.y);
  vec3 p = mix(mix(from, bend, t), mix(bend, to, t), t);
  ${PLACE}
  gl_PointSize = clamp(timing.z * focal / gl_Position.w, 2.0, 40.0);
  tint = vec4(paint, sin(t * 3.14159) * .9 * reveal);
}`,
    SPRITE,
  ],
  plates: [
    `#version 300 es
precision highp float;
uniform mat4 view;
uniform float reveal;
in vec3 position; in vec2 uv;
out vec2 at;
void main() {
  gl_Position = view * vec4(position * mix(.84, 1.0, reveal), 1.0);
  at = uv;
}`,
    `#version 300 es
precision mediump float;
uniform sampler2D picture;
uniform float alpha;
in vec2 at;
out vec4 color;
void main() {
  vec4 texel = texture(picture, at);
  color = vec4(texel.rgb, texel.a * alpha);
}`,
  ],
} as const

type Layout = [name: string, size: number][]
const LAYOUTS: Record<'points' | 'lines' | 'flows', Layout> = {
  points: [
    ['position', 3],
    ['paint', 4],
    ['size', 1],
  ],
  lines: [
    ['position', 3],
    ['paint', 4],
  ],
  flows: [
    ['from', 3],
    ['bend', 3],
    ['to', 3],
    ['paint', 3],
    ['timing', 3],
  ],
}

const FIELD = (18 * Math.PI) / 180

/** Turns a point the way the camera does, about the y axis then the x axis. */
function turn([x, y, z]: Vec, yaw: number, pitch: number): Vec {
  const tx = x * Math.cos(yaw) + z * Math.sin(yaw)
  const tz = -x * Math.sin(yaw) + z * Math.cos(yaw)
  return [tx, y * Math.cos(pitch) - tz * Math.sin(pitch), y * Math.sin(pitch) + tz * Math.cos(pitch)]
}

interface Batch {
  array: WebGLVertexArrayObject
  buffer: WebGLBuffer
  count: number
}

export class Renderer {
  private programs = {} as Record<keyof typeof SOURCES, WebGLProgram>
  private batches = {} as Record<keyof typeof LAYOUTS, Batch>
  private plate!: Batch
  private textures = new Map<HTMLCanvasElement, WebGLTexture>()
  private quads: Quad[] = []
  private outline: Vec[] = []
  private centre: Vec = [0, 0, 0]
  private matrix = new Float32Array(16)
  private width = 1
  private height = 1
  private ratio = 1
  private distance = 1000

  static create(canvas: HTMLCanvasElement): Renderer | undefined {
    const gl = canvas.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: true })
    if (!gl) return
    try {
      return new Renderer(gl)
    } catch (error) {
      console.error(error)
    }
  }

  private constructor(private gl: WebGL2RenderingContext) {
    for (const name of Object.keys(SOURCES) as (keyof typeof SOURCES)[]) {
      this.programs[name] = this.link(SOURCES[name][0], SOURCES[name][1])
    }
    for (const name of Object.keys(LAYOUTS) as (keyof typeof LAYOUTS)[])
      this.batches[name] = this.batch(this.programs[name], LAYOUTS[name])
    this.plate = this.batch(this.programs.plates, [
      ['position', 3],
      ['uv', 2],
    ])
    gl.enable(gl.BLEND)
  }

  private link(vertex: string, fragment: string): WebGLProgram {
    const gl = this.gl
    const program = gl.createProgram()
    for (const [type, source] of [
      [gl.VERTEX_SHADER, vertex],
      [gl.FRAGMENT_SHADER, fragment],
    ] as const) {
      const shader = gl.createShader(type)!
      gl.shaderSource(shader, source)
      gl.compileShader(shader)
      gl.attachShader(program, shader)
      gl.deleteShader(shader)
    }
    gl.linkProgram(program)
    if (!gl.getProgramParameter(program, gl.LINK_STATUS))
      throw new Error(gl.getProgramInfoLog(program) ?? 'WebGL link failed')
    return program
  }

  private batch(program: WebGLProgram, layout: Layout): Batch {
    const gl = this.gl
    const array = gl.createVertexArray()
    const buffer = gl.createBuffer()
    gl.bindVertexArray(array)
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer)
    const stride = layout.reduce((sum, [, size]) => sum + size, 0) * 4
    let offset = 0
    for (const [name, size] of layout) {
      const location = gl.getAttribLocation(program, name)
      if (location >= 0) {
        gl.enableVertexAttribArray(location)
        gl.vertexAttribPointer(location, size, gl.FLOAT, false, stride, offset)
      }
      offset += size * 4
    }
    gl.bindVertexArray(null)
    return { array, buffer, count: 0 }
  }

  private fill(batch: Batch, values: number[], stride: number) {
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, batch.buffer)
    this.gl.bufferData(this.gl.ARRAY_BUFFER, new Float32Array(values), this.gl.STATIC_DRAW)
    batch.count = values.length / stride
  }

  set(scene: Scene) {
    this.fill(this.batches.points, scene.points, 8)
    this.fill(this.batches.lines, scene.lines, 7)
    this.fill(this.batches.flows, scene.flows, 15)
    this.quads = scene.quads
    const used = new Set(scene.quads.map((quad) => quad.image))
    for (const [image, texture] of this.textures) {
      if (!used.has(image)) {
        this.gl.deleteTexture(texture)
        this.textures.delete(image)
      }
    }

    // What the camera has to keep in frame.
    const marks: Vec[] = []
    for (let i = 0; i < scene.lines.length; i += 7) marks.push([scene.lines[i], scene.lines[i + 1], scene.lines[i + 2]])
    for (let i = 0; i < scene.points.length; i += 8)
      marks.push([scene.points[i], scene.points[i + 1], scene.points[i + 2]])
    for (const label of scene.labels)
      marks.push(label.at, [label.at[0], label.at[1] + (label.note ? 20 : 8), label.at[2]])
    const low: Vec = [Infinity, Infinity, Infinity]
    const high: Vec = [-Infinity, -Infinity, -Infinity]
    for (const mark of marks) {
      for (let axis = 0; axis < 3; axis++) {
        if (mark[axis] < low[axis]) low[axis] = mark[axis]
        if (mark[axis] > high[axis]) high[axis] = mark[axis]
      }
    }
    this.centre = marks.length ? [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, (low[2] + high[2]) / 2] : [0, 0, 0]
    this.outline = marks
  }

  resize(width: number, height: number, ratio: number) {
    this.width = Math.max(1, width)
    this.height = Math.max(1, height)
    this.ratio = ratio
    const canvas = this.gl.canvas as HTMLCanvasElement
    canvas.width = Math.round(this.width * ratio)
    canvas.height = Math.round(this.height * ratio)
  }

  /** Sets the distance at which the whole scene fits when seen from `yaw` and `pitch`. */
  frame(yaw: number, pitch: number) {
    const tall = Math.tan(FIELD)
    const wide = (tall * this.width) / this.height
    let distance = 200
    for (const mark of this.outline) {
      const [x, y, z] = turn([mark[0] - this.centre[0], mark[1] - this.centre[1], mark[2] - this.centre[2]], yaw, pitch)
      distance = Math.max(
        distance,
        z + Math.abs(x) / (wide * 0.96),
        z + Math.abs(y) / (tall * (this.width < 600 ? 0.76 : 0.86))
      )
    }
    this.distance = distance
  }

  private look({ yaw, pitch, zoom }: Camera) {
    const distance = this.distance / zoom
    const tall = Math.tan(FIELD)
    const fx = 1 / ((tall * this.width) / this.height)
    const fy = 1 / tall
    const near = 1
    const far = distance + 6000
    const depth = (far + near) / (near - far)
    const lift = (2 * far * near) / (near - far)
    // Columns of the camera transform are the turned unit axes.
    const axes = [turn([1, 0, 0], yaw, pitch), turn([0, 1, 0], yaw, pitch), turn([0, 0, 1], yaw, pitch)]
    const moved = turn([-this.centre[0], -this.centre[1], -this.centre[2]], yaw, pitch)
    moved[2] -= distance
    const out = this.matrix
    axes.forEach(([x, y, z], column) => out.set([x * fx, y * fy, z * depth, -z], column * 4))
    out.set([moved[0] * fx, moved[1] * fy, moved[2] * depth + lift, -moved[2]], 12)
  }

  /** Where a point falls on the canvas, in CSS pixels, after the last `draw`. */
  project([x, y, z]: Vec): [number, number] | undefined {
    const m = this.matrix
    const w = m[3] * x + m[7] * y + m[11] * z + m[15]
    if (w <= 0) return
    return [
      (((m[0] * x + m[4] * y + m[8] * z + m[12]) / w + 1) / 2) * this.width,
      ((1 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w) / 2) * this.height,
    ]
  }

  private texture(image: HTMLCanvasElement) {
    const gl = this.gl
    let texture = this.textures.get(image)
    if (!texture) {
      texture = gl.createTexture()
      gl.bindTexture(gl.TEXTURE_2D, texture)
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
      this.textures.set(image, texture)
    }
    gl.bindTexture(gl.TEXTURE_2D, texture)
  }

  private use(name: keyof typeof SOURCES, reveal: number) {
    const gl = this.gl
    const program = this.programs[name]
    gl.useProgram(program)
    gl.uniformMatrix4fv(gl.getUniformLocation(program, 'view'), false, this.matrix)
    gl.uniform1f(gl.getUniformLocation(program, 'reveal'), reveal)
    gl.uniform1f(gl.getUniformLocation(program, 'focal'), (this.height * this.ratio) / (2 * Math.tan(FIELD)))
    return program
  }

  draw(camera: Camera, time: number, reveal: number) {
    const gl = this.gl
    this.look(camera)
    gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight)
    gl.clearColor(0, 0, 0, 0)
    gl.clear(gl.COLOR_BUFFER_BIT)

    if (this.quads.length) {
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
      const program = this.use('plates', reveal)
      gl.bindVertexArray(this.plate.array)
      for (const quad of this.quads) {
        const [tl, tr, br, bl] = quad.corners
        this.fill(this.plate, [...tl, 0, 0, ...tr, 1, 0, ...br, 1, 1, ...tl, 0, 0, ...br, 1, 1, ...bl, 0, 1], 5)
        this.texture(quad.image)
        gl.uniform1f(gl.getUniformLocation(program, 'alpha'), quad.alpha * reveal)
        gl.drawArrays(gl.TRIANGLES, 0, 6)
      }
    }

    // Light adds up, so the order of marks does not matter.
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE, gl.ONE, gl.ONE)
    for (const [name, mode] of [
      ['lines', gl.LINES],
      ['points', gl.POINTS],
      ['flows', gl.POINTS],
    ] as const) {
      const batch = this.batches[name]
      if (!batch.count) continue
      const program = this.use(name, reveal)
      if (name === 'flows') gl.uniform1f(gl.getUniformLocation(program, 'time'), time)
      gl.bindVertexArray(batch.array)
      gl.drawArrays(mode, 0, batch.count)
    }
    gl.bindVertexArray(null)
  }

  dispose() {
    const gl = this.gl
    for (const texture of this.textures.values()) gl.deleteTexture(texture)
    for (const batch of [...Object.values(this.batches), this.plate]) {
      gl.deleteBuffer(batch.buffer)
      gl.deleteVertexArray(batch.array)
    }
    for (const program of Object.values(this.programs)) gl.deleteProgram(program)
    this.textures.clear()
  }
}
