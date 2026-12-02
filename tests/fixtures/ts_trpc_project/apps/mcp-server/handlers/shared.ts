export type RouterRecord = Record<string, unknown>;

export const callRouterMethod = async (
  routerRecord: RouterRecord,
  methodName: string,
  args: unknown
): Promise<unknown> => {
  const method = routerRecord[methodName] as ((args: unknown) => Promise<unknown>) | undefined;
  if (!method) {
    throw new Error(`Method ${methodName} not available on router`);
  }
  return await method(args);
};
