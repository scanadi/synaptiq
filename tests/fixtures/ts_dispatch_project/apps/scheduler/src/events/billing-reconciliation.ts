// Synthetic scheduler registry record with a two-hop const name.
type ScheduledEvent = {
  name: string;
  cronPattern: string;
  handler: () => Promise<void>;
};

export const BILLING_RECONCILIATION_EVENT_NAME = "billing-reconciliation";
const EVENT_NAME = BILLING_RECONCILIATION_EVENT_NAME;

async function runBillingReconciliation(): Promise<void> {
  return;
}

export const billingReconciliationEvent: ScheduledEvent = {
  name: EVENT_NAME,
  cronPattern: "0 0 * * *",
  handler: runBillingReconciliation,
};
