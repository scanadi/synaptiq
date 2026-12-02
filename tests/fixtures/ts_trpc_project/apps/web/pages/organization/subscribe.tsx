import { createClient } from "../../client";

export async function subscribeLoader() {
  const client = createClient();
  const { enabled: stripeBillingEnabled } = await client.billing.getStripeBillingStatus.query();
  const health = await client.health.query();
  return stripeBillingEnabled && health;
}

export async function unknownProcedureLoader() {
  const client = createClient();
  return client.billing.notAProcedure.query();
}
