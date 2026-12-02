// Synthetic Stripe-webhook-shaped dispatcher: block-bodied string
// cases, a stacked fall-through pair, the same callee reached from three cases.
import { applySubscriptionStateUpdate, recordInvoice } from "./subscription_state";

type StripeEvent = { id: string; type: string; data: { object: unknown } };

export function createWebhookPlugin() {
  return {
    onEvent: async (event: unknown) => {
      const e = event as StripeEvent;
      try {
        switch (e.type) {
          case "checkout.session.completed": {
            await markCheckoutComplete(e.id);
            break;
          }
          case "invoice.payment_succeeded":
          case "invoice.payment_failed": {
            await recordInvoice(e.data.object);
            break;
          }
          case "customer.subscription.created": {
            const subscription = e.data.object;
            await applySubscriptionStateUpdate({ subscription, insertIfMissing: true });
            break;
          }
          case "customer.subscription.updated": {
            const subscription = e.data.object;
            await applySubscriptionStateUpdate({ subscription, insertIfMissing: false });
            break;
          }
          case "customer.subscription.deleted": {
            const { organizationDeleted } = await applySubscriptionStateUpdate({
              subscription: e.data.object,
              insertIfMissing: false,
            });
            if (organizationDeleted) {
              await markCheckoutComplete(e.id);
            }
            break;
          }
          default:
            logUnhandled(e.type);
        }
      } catch (err) {
        logUnhandled(String(err));
      }
    },
  };
}

async function markCheckoutComplete(id: string) {
  return id;
}

function logUnhandled(type: string) {
  return type;
}
