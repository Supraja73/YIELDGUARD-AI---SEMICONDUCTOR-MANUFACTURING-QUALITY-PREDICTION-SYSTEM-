/** Formatting helpers. They never invent values: null/undefined render as an em dash. */
const EMPTY = '—';

export function formatNumber(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return EMPTY;
  return value.toLocaleString('en-US', { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

export function formatPercent(fraction: number | null | undefined, digits = 1): string {
  if (fraction === null || fraction === undefined || Number.isNaN(fraction)) return EMPTY;
  return `${(fraction * 100).toFixed(digits)}%`;
}

export function formatTimestamp(iso: string | null | undefined): string {
  if (!iso) return EMPTY;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return EMPTY;
  return d.toISOString().replace('T', ' ').slice(0, 19) + 'Z';
}

/** Five significant digits, no trailing zeros. For sensor readings of unknown scale. */
export function formatSig(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return EMPTY;
  return Number(value.toPrecision(5)).toString();
}
