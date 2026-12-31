import { gateway, owns } from '../gateway'

export default defineEventHandler(async (event) => {
  const [path] = event.path.split('?', 1)
  if (!owns(path!)) return
  // The gateway writes the response itself, also when the client leaves before there is one.
  event._handled = true
  await gateway(event.node.req, event.node.res)
})
