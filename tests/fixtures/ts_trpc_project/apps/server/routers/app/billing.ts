import { protectedProcedure, router } from "../../trpc";

async function readBillingFlag(userId: string) {
  return userId.length > 0;
}

export const billingRouter = router({
  getStripeBillingStatus: protectedProcedure
    .input({ organizationId: "string" })
    .query(async ({ ctx }) => {
      const enabled = await readBillingFlag(ctx.userId);
      return { enabled };
    }),
  refund: protectedProcedure.mutation(async () => {
    return readBillingFlag("refund");
  }),
});
