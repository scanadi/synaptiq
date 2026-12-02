export function formatMoney(cents: number): string {
  return `$${cents / 100}`;
}
