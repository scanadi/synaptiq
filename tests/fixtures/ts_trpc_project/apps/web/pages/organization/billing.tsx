import { createClient } from "../../client";

export async function loader() {
  const client = createClient();
  const { enabled } = await client.billing.getStripeBillingStatus.query();
  return enabled;
}
