import { mountSuspended } from '@nuxt/test-utils/runtime'
import { describe, expect, test } from 'vitest'
import { NuxtImg } from '#components'
import SignIn from '../../../packages/ui/src/components/SignIn.vue'
import { partsKey } from '../../../packages/ui/src/parts'
import DashboardIcon from '../app/components/DashboardIcon.vue'
import { icons } from '../app/icons'

describe('the dashboard under Nuxt', () => {
  test.each(Object.keys(icons) as (keyof typeof icons)[])('draws the %s icon from the build', async (name) => {
    const icon = await mountSuspended(DashboardIcon, { props: { name } })
    expect(icon.find('svg').element.childElementCount).toBeGreaterThan(0)
  })

  test('shows the logo on the sign-in page', async () => {
    const page = await mountSuspended(SignIn, {
      props: { kind: 'master', signIn: async () => {} },
      global: { provide: { [partsKey as symbol]: { image: NuxtImg } } },
    })
    expect(page.find('img').attributes('src')).toMatch(/svg/)
  })
})
