export async function applySubscriptionStateUpdate(args: {
  subscription: unknown;
  insertIfMissing: boolean;
}) {
  return { organizationDeleted: !args.insertIfMissing };
}

export async function recordInvoice(invoice: unknown) {
  return invoice;
}
