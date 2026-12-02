// Synthetic producer: builds a typed message and publishes it.
type CompanyTenantRecoveryEvent = { type: "companyTenantRecovery"; jobId: string };

async function publish(message: unknown): Promise<void> {
  return void message;
}

export async function publishTenantRecoveryEvents(jobId: string): Promise<void> {
  const event: CompanyTenantRecoveryEvent = {
    type: "companyTenantRecovery",
    jobId,
  };
  await publish(event);
}

export function reportVerdict(): unknown {
  // Same key as a `type` case below, but on another property: never a producer.
  return { verdict: "failed" };
}
