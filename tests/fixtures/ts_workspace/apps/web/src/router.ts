function load() {
  return 1;
}

export const billingRouter = {
  getStripeBillingStatus: protectedProcedure.query(load),
};
