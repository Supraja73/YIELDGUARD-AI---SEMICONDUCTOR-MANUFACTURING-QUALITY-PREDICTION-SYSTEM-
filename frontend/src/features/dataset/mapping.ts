import type { ModelVersion } from '@/types/ml';
import type { ParsedDataset } from './types';

/** Feature-to-column mapping. Maps are explicit: nothing is reordered or filled in without being shown to the user. */
export type FeatureMap = Record<string, string>;

export function sensorNames(ds: ParsedDataset): string[] {
  return ds.sensorIdx.map((i) => ds.columns[i]!.name);
}

/** Exact, case-sensitive name matches only. */
export function autoMap(features: string[], ds: ParsedDataset): FeatureMap {
  const names = new Set(sensorNames(ds));
  const map: FeatureMap = {};
  for (const f of features) if (names.has(f)) map[f] = f;
  return map;
}

/** Map by column order. Only valid when the counts are equal; the caller must make the user confirm it. */
export function positionalMap(features: string[], ds: ParsedDataset): FeatureMap | null {
  const names = sensorNames(ds);
  if (names.length !== features.length) return null;
  const map: FeatureMap = {};
  features.forEach((f, i) => { map[f] = names[i]!; });
  return map;
}

export interface MappingStatus {
  mapped: number;
  unmappedFeatures: string[];
  unusedColumns: string[];
  /** Columns assigned to more than one feature. */
  duplicates: string[];
  complete: boolean;
}

export function mappingStatus(features: string[], map: FeatureMap, ds: ParsedDataset): MappingStatus {
  const valid = new Set(sensorNames(ds));
  const counts = new Map<string, number>();
  const unmapped: string[] = [];
  for (const f of features) {
    const col = map[f];
    if (col && valid.has(col)) counts.set(col, (counts.get(col) ?? 0) + 1);
    else unmapped.push(f);
  }
  const duplicates = [...counts].filter(([, n]) => n > 1).map(([c]) => c);
  const used = new Set(counts.keys());
  return {
    mapped: features.length - unmapped.length,
    unmappedFeatures: unmapped,
    unusedColumns: sensorNames(ds).filter((c) => !used.has(c)),
    duplicates,
    complete: unmapped.length === 0 && duplicates.length === 0,
  };
}

export interface Eligibility {
  eligible: boolean;
  reason: string | null;
  missingFraction: number | null;
}

export function rowEligibility(ds: ParsedDataset, row: number, model: ModelVersion | null, map: FeatureMap): Eligibility {
  if (!model) return { eligible: false, reason: 'No model is available to score this row.', missingFraction: null };
  if (model.features.length === 0) return { eligible: false, reason: 'The model does not list its expected features.', missingFraction: null };
  let missing = 0;
  for (const f of model.features) {
    const col = map[f];
    const idx = col ? ds.columns.findIndex((c) => c.name === col) : -1;
    const v = idx >= 0 ? ds.values[idx] : null;
    if (!v || Number.isNaN(v[row]!)) missing++;
  }
  const fraction = missing / model.features.length;
  const limit = model.maxMissingFraction ?? 0.5;
  if (fraction > limit) return { eligible: false, reason: `${(fraction * 100).toFixed(0)}% of required features are missing. This model accepts at most ${(limit * 100).toFixed(0)}%.`, missingFraction: fraction };
  return { eligible: true, reason: null, missingFraction: fraction };
}

export function buildFeatureVector(ds: ParsedDataset, row: number, model: ModelVersion, map: FeatureMap): Record<string, number | null> {
  const out: Record<string, number | null> = {};
  for (const f of model.features) {
    const col = map[f];
    const idx = col ? ds.columns.findIndex((c) => c.name === col) : -1;
    const v = idx >= 0 ? ds.values[idx]![row]! : NaN;
    out[f] = Number.isNaN(v) ? null : v;
  }
  return out;
}

/** Mappings belong to a feature list, not a version label: two versions expecting identical features share one mapping. */
export function mappingKey(model: ModelVersion): string {
  let h = 2166136261;
  const s = model.features.join('\u0001');
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return `${model.features.length}:${h >>> 0}`;
}
