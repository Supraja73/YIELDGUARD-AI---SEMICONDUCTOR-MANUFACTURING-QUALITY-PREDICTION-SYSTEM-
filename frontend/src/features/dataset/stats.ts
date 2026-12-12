export interface SensorStats {
  n: number;
  missing: number;
  missingFraction: number;
  mean: number | null;
  variance: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
  constant: boolean;
}

export function columnStats(v: Float64Array): SensorStats {
  let n = 0, sum = 0, min = Infinity, max = -Infinity;
  for (let i = 0; i < v.length; i++) {
    const x = v[i]!;
    if (Number.isNaN(x)) continue;
    n++; sum += x;
    if (x < min) min = x;
    if (x > max) max = x;
  }
  const missing = v.length - n;
  if (n === 0) return { n, missing, missingFraction: 1, mean: null, variance: null, std: null, min: null, max: null, constant: false };
  const mean = sum / n;
  let ss = 0;
  for (let i = 0; i < v.length; i++) { const x = v[i]!; if (!Number.isNaN(x)) ss += (x - mean) ** 2; }
  const variance = n > 1 ? ss / (n - 1) : 0;
  return { n, missing, missingFraction: missing / v.length, mean, variance, std: Math.sqrt(variance), min, max, constant: max === min };
}

export interface Histogram { edges: number[]; counts: number[] }

export function histogram(v: Float64Array, bins = 24): Histogram | null {
  let min = Infinity, max = -Infinity, n = 0;
  for (let i = 0; i < v.length; i++) { const x = v[i]!; if (Number.isNaN(x)) continue; n++; if (x < min) min = x; if (x > max) max = x; }
  if (n === 0) return null;
  if (min === max) return { edges: [min - 0.5, max + 0.5], counts: [n] };
  const width = (max - min) / bins;
  const counts = new Array<number>(bins).fill(0);
  for (let i = 0; i < v.length; i++) {
    const x = v[i]!;
    if (Number.isNaN(x)) continue;
    counts[Math.min(bins - 1, Math.floor((x - min) / width))]!++;
  }
  return { edges: Array.from({ length: bins + 1 }, (_, i) => min + i * width), counts };
}

/** Share of non-missing values at or below x, in [0, 1]. */
export function percentileRank(v: Float64Array, x: number): number | null {
  let n = 0, below = 0;
  for (let i = 0; i < v.length; i++) { const y = v[i]!; if (Number.isNaN(y)) continue; n++; if (y <= x) below++; }
  return n === 0 ? null : below / n;
}

/** Pearson correlation over rows where both values are present. Returns null with fewer than 3 pairs or zero variance. */
export function pearson(a: Float64Array, b: Float64Array): { r: number; n: number } | null {
  let n = 0, sa = 0, sb = 0;
  for (let i = 0; i < a.length; i++) { const x = a[i]!, y = b[i]!; if (Number.isNaN(x) || Number.isNaN(y)) continue; n++; sa += x; sb += y; }
  if (n < 3) return null;
  const ma = sa / n, mb = sb / n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < a.length; i++) { const x = a[i]!, y = b[i]!; if (Number.isNaN(x) || Number.isNaN(y)) continue; sab += (x - ma) * (y - mb); saa += (x - ma) ** 2; sbb += (y - mb) ** 2; }
  if (saa === 0 || sbb === 0) return null;
  return { r: sab / Math.sqrt(saa * sbb), n };
}

/** Counts per bin for fixed edges. Values outside the range are clipped into the first or last bin. */
export function histogramOnEdges(v: Float64Array, edges: number[]): number[] {
  const bins = edges.length - 1;
  const counts = new Array<number>(Math.max(0, bins)).fill(0);
  if (bins < 1) return counts;
  const lo = edges[0]!, hi = edges[bins]!;
  const width = (hi - lo) / bins;
  for (let i = 0; i < v.length; i++) {
    const x = v[i]!;
    if (Number.isNaN(x)) continue;
    counts[width > 0 ? Math.min(bins - 1, Math.max(0, Math.floor((x - lo) / width))) : 0]!++;
  }
  return counts;
}

export function binIndex(edges: number[], x: number): number {
  const bins = edges.length - 1;
  if (bins < 1) return 0;
  const lo = edges[0]!, hi = edges[bins]!;
  const width = (hi - lo) / bins;
  return width > 0 ? Math.min(bins - 1, Math.max(0, Math.floor((x - lo) / width))) : 0;
}
