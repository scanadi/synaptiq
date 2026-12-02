export function loader(client: any) {
  return client.billing.getStripeBillingStatus.query();
}
