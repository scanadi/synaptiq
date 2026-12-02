import type { Num } from "../lib/math";
import { add } from "../lib/math";
import { mul } from "../lib/math";
import { shout, minus } from "../lib/relay";

export function run(n: Num): string {
  add(n, 1);
  mul(n, 2);
  minus(n, 3);
  return shout("x");
}
