export async function upsertSubscriptionFromStripe(event: unknown) {
  await writeSubscriptionRow(event);
}

async function writeSubscriptionRow(event: unknown) {
  return event;
}
