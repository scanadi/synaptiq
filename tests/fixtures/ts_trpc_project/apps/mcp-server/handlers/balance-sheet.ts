import { callRouterMethod, type RouterRecord } from "./shared";

export const balanceSheet = async ({ args, caller }: { args: object; caller: any }) => {
  const result = await callRouterMethod(
    caller.balanceSheets as RouterRecord,
    "getBalanceSheetView",
    {
      ...args,
      mode: "comparison",
    }
  );
  return { result };
};
