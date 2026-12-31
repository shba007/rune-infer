import { setTimeout as sleep } from 'node:timers/promises'
import type { CloudModel } from './config'

const MINUTE = 60_000
const DEFAULT_PAUSE_MS = 10_000

/** Keeps the requests to one cloud model within the limits of the catalog. */
class Limiter {
  private readonly sent: number[] = []
  private readonly waiting: (() => void)[] = []
  private active = 0
  private pausedUntil = 0

  constructor(private readonly limits: CloudModel['remote']['rate_limit']) {}

  /** Waits for a turn. Answers with the function that ends it, or with the reason why there is none. */
  async enter(signal: AbortSignal): Promise<(() => void) | string> {
    const { queue_timeout_seconds: seconds, requests_per_minute: perMinute, max_concurrent: most } = this.limits
    const deadline = performance.now() + seconds * 1000
    if (this.active < most) this.active++
    else if (!(await this.turn(seconds * 1000, signal))) {
      return `${most} requests are already in progress, and none finished within ${seconds} seconds`
    }
    for (;;) {
      const now = performance.now()
      while (this.sent.length && now - this.sent[0]! >= MINUTE) this.sent.shift()
      const full = this.sent.length >= perMinute ? this.sent[0]! + MINUTE - now : 0
      const wait = Math.max(full, this.pausedUntil - now)
      if (wait <= 0) break
      if (now + wait > deadline) {
        this.leave()
        return full
          ? `the limit of ${perMinute} requests per minute is reached`
          : 'the provider asked for a pause, which lasts longer than a request may wait'
      }
      await sleep(wait, undefined, { signal }).catch(() => {})
      if (signal.aborted) {
        this.leave()
        return 'the client left'
      }
    }
    this.sent.push(performance.now())
    let held = true
    return () => {
      if (held) this.leave()
      held = false
    }
  }

  pause(ms = DEFAULT_PAUSE_MS) {
    // Longer pauses are asked for again, in case the owner has raised the limit meanwhile.
    this.pausedUntil = performance.now() + Math.min(ms, MINUTE)
  }

  private leave() {
    const next = this.waiting.shift()
    if (next) next()
    else this.active--
  }

  private turn(ms: number, signal: AbortSignal): Promise<boolean> {
    return new Promise((resolve) => {
      const settle = (granted: boolean) => {
        clearTimeout(timer)
        signal.removeEventListener('abort', giveUp)
        const at = this.waiting.indexOf(grant)
        if (at >= 0) this.waiting.splice(at, 1)
        resolve(granted)
      }
      const grant = () => settle(true)
      const giveUp = () => settle(false)
      const timer = setTimeout(giveUp, ms)
      if (signal.aborted) return giveUp()
      signal.addEventListener('abort', giveUp)
      this.waiting.push(grant)
    })
  }
}

const limiters = new Map<string, Limiter>()

export function limiterOf(model: CloudModel): Limiter {
  let limiter = limiters.get(model.id)
  if (!limiter) limiters.set(model.id, (limiter = new Limiter(model.remote.rate_limit)))
  return limiter
}
