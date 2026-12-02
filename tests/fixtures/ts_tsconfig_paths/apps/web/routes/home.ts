import { formatMoney } from "@app/lib/format";
import { contractFor } from "@acme/contracts";
import { ghost } from "@missing/ghost";

export function renderHome(): string {
  contractFor("home");
  ghost();
  return formatMoney(100);
}
