export async function getCurrentPricing(input: { organizationId: string }) {
  return computePrice(input.organizationId);
}

function computePrice(organizationId: string) {
  return organizationId.length;
}
