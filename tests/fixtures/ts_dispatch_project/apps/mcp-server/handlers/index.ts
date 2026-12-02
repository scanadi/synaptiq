// Synthetic string-keyed handler map.
import { incomeStatement } from "./income-statement";
import { kpi } from "./kpi";

type ToolHandler = (ctx: unknown) => Promise<unknown>;

export const toolHandlers: Record<string, ToolHandler> = {
  kpi,
  "income-statement": incomeStatement,
};
