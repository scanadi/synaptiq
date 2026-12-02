import { protectedProcedure, router } from "../../trpc";

function buildBalanceSheetView(mode: string) {
  return { mode };
}

export const balanceSheetsRouter = router({
  getBalanceSheetView: protectedProcedure
    .input({ mode: "string" })
    .query(async ({ input }) => buildBalanceSheetView(input.mode)),
});
