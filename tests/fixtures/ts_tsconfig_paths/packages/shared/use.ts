import { contractFor } from "@acme/contracts";

export function sharedCaller(): string {
  return contractFor("shared");
}
