// Synthetic event-ingest-shaped dispatcher: a string switch on
// evt.type, a stacked fall-through group, a nested switch, and a callee that is
// also called unconditionally after its switch.
type DaemonEvent = { type: string; jobId?: string; mode?: string };

export async function handleEvent(evt: DaemonEvent, deps?: object): Promise<void> {
  switch (evt.type) {
    case "companySync":
    case "companyResync":
      await handleSyncEvent(evt);
      break;

    case "companyTenantRecovery":
      if (!deps) {
        throw new Error("Event ingestion requires dependencies");
      }
      await handleTenantRecoveryEvent(evt, deps);
      break;

    case "consolidation":
      switch (evt.mode) {
        case "full":
          await handleConsolidationEvent(evt);
          break;
        default:
          await handleSyncEvent(evt);
      }
      break;

    default:
      await handleUnknownEvent(evt);
  }
}

export async function handleAudited(evt: DaemonEvent): Promise<void> {
  switch (evt.type) {
    case "cancelJob":
      await auditEvent(evt);
      break;
  }
  await auditEvent(evt);
}

async function handleSyncEvent(evt: DaemonEvent) {
  return evt;
}
async function handleTenantRecoveryEvent(evt: DaemonEvent, deps: object) {
  return [evt, deps];
}
async function handleConsolidationEvent(evt: DaemonEvent) {
  return evt;
}
async function handleUnknownEvent(evt: DaemonEvent) {
  return evt;
}
async function auditEvent(evt: DaemonEvent) {
  return evt;
}
