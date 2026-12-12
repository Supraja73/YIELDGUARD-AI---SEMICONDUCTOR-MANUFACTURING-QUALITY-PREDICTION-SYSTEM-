import type { RiskCategory } from '@/types/ml';

/**
 * Risk category policy (documented in PROJECT_CONTRACT.md §7).
 * The category depends on the ratio of the model score to the model's own decision threshold, so it stays
 * meaningful for imbalanced data where useful thresholds are small. It describes how far above or below the
 * decision line a score sits. It is not an estimate of true failure likelihood.
 */
export const RISK_POLICY: ReadonlyArray<{ category: RiskCategory; label: string; rule: string }> = [
  { category: 'low', label: 'Low', rule: 'score below 0.5 × threshold' },
  { category: 'elevated', label: 'Elevated', rule: 'score from 0.5 × threshold up to the threshold' },
  { category: 'high', label: 'High', rule: 'score from the threshold up to 1.5 × threshold' },
  { category: 'critical', label: 'Critical', rule: 'score at or above 1.5 × threshold' },
];

export function riskCategory(score: number | null, threshold: number): RiskCategory | null {
  if (score === null || !(threshold > 0)) return null;
  // Rounded so exact-boundary scores are deterministic (0.15 / 0.1 is 1.4999999999999998 in floating point).
  // Must match backend/app/services/risk.py.
  const ratio = Math.round((score / threshold) * 1e9) / 1e9;
  if (ratio < 0.5) return 'low';
  if (ratio < 1) return 'elevated';
  if (ratio < 1.5) return 'high';
  return 'critical';
}

export const riskLabel = (c: RiskCategory | null) => (c ? RISK_POLICY.find((r) => r.category === c)!.label : 'Not available');
