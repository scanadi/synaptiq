import { getCurrentPricing } from "./functions/billing";
import { protectedProcedure, router } from "./trpc";

async function requireBillingContext(userId: string) {
  return userId;
}

export const billingRouter = router({
  getCurrentPricing: protectedProcedure
    .input({ organizationId: "string" })
    .query(async ({ ctx }) => {
      const organizationId = await requireBillingContext(ctx.userId);
      return getCurrentPricing({ organizationId });
    }),
  getStripeBillingStatus: protectedProcedure.query(async () => {
    return { enabled: true };
  }),
});
