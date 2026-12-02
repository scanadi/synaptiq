import { protectedProcedure, router } from "../../trpc";

function pickKpiKey(name: string) {
  return name;
}

export const kpiRouter = router({
  listKpis: protectedProcedure.query(async () => {
    return pickKpiKey("list");
  }),
  runKpi: protectedProcedure.query(async ({ input, ctx }) => {
    const caller = kpiRouter.createCaller(ctx) as unknown as Record<
      string,
      (procedureInput: unknown) => Promise<unknown>
    >;
    return caller[pickKpiKey(input.name)](input);
  }),
});
