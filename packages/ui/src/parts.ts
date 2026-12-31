import type { Component, InjectionKey } from 'vue'

/** What a host may bring in place of the plain parts. The master brings its Nuxt modules' components. */
export interface Parts {
  /** Takes the `name` of one of the icons here. */
  icon?: Component
  image?: Component
}

export const partsKey: InjectionKey<Parts> = Symbol('parts')
