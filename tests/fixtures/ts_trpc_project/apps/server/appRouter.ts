import { balanceSheetsRouter } from "./routers/app/balance-sheets";
import { billingRouter } from "./routers/app/billing";
import { kpiRouter } from "./routers/app/kpis";
import { publicProcedure, router } from "./trpc";

function ping() {
  return "pong";
}

export const appRouter = router({
  billing: billingRouter,
  balanceSheets: balanceSheetsRouter,
  kpi: kpiRouter,
  health: publicProcedure.query(() => ping()),
});
