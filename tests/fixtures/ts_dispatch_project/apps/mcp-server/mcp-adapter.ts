// Synthetic reader of an imported handler map.
import { toolHandlers } from "./handlers";

export async function callTool(name: string, ctx: unknown) {
  const handler = toolHandlers[name];
  return handler ? await handler(ctx) : null;
}
