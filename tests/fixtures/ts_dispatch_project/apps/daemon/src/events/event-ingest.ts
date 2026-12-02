// Synthetic consumer: a string switch on evt.type.
type DaemonEvent = { type: string; jobId?: string };

export async function handleEvent(evt: DaemonEvent): Promise<void> {
  switch (evt.type) {
    case "companySync":
      await handleSyncEvent(evt);
      break;
    case "companyTenantRecovery":
      await handleTenantRecoveryEvent(evt);
      break;
    case "failed":
      await handleFailedEvent(evt);
      break;
  }
}

async function handleSyncEvent(evt: DaemonEvent) {
  return evt;
}
async function handleTenantRecoveryEvent(evt: DaemonEvent) {
  return evt;
}
async function handleFailedEvent(evt: DaemonEvent) {
  return evt;
}
