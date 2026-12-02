import { upsertSubscriptionFromStripe } from "./subscription-sync";

export function createStripeAuthPlugin() {
  const plugin = stripePlugin({
    subscription: {
      plans: async () => [{ name: "org-dynamic" }],
      authorizeReference: async ({ user }) => {
        return checkMembership(user);
      },
    },
    onEvent: async (event) => {
      switch (event.type) {
        case "customer.subscription.updated":
          await upsertSubscriptionFromStripe(event);
          break;
        default:
          break;
      }
    },
  });
  return {
    ...plugin,
    hooks: {
      before: [
        {
          matcher: (ctx) => ctx.path === "/subscription/upgrade",
          handler: createAuthMiddleware(async (ctx) => {
            await assertCheckoutMembership(ctx);
          }),
        },
      ],
    },
  };
}

function stripePlugin(options: unknown) {
  return options;
}

function checkMembership(user: unknown) {
  return Boolean(user);
}

function createAuthMiddleware(fn: unknown) {
  return fn;
}

async function assertCheckoutMembership(ctx: unknown) {
  return ctx;
}
