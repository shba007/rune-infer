import { loadSettings, settings } from '../gateway/config'

export default defineNitroPlugin(() => {
  try {
    loadSettings()
  } catch (error) {
    console.error(`Could not start the master: ${(error as Error).message}`)
    process.exit(1)
  }
  // Nitro reads these after its plugins have run.
  process.env.NITRO_HOST = settings.host
  process.env.NITRO_PORT = String(settings.port)
})
