import { createStripeAuthPlugin } from "./plugin";

export function buildAuth() {
  return createStripeAuthPlugin();
}
