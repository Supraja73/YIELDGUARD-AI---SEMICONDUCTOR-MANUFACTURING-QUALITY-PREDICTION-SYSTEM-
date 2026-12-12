import { describe, expect, it } from 'vitest';
import { riskCategory } from './riskPolicy';

// The same boundary table is asserted in backend/tests/api/test_api.py so the two implementations cannot drift.
describe('risk policy', () => {
  it.each([[0.0, 'low'], [0.0499, 'low'], [0.05, 'elevated'], [0.0999, 'elevated'], [0.1, 'high'], [0.1499, 'high'], [0.15, 'critical'], [0.9, 'critical']] as const)(
    'score %s at threshold 0.1 is %s', (score, expected) => expect(riskCategory(score, 0.1)).toBe(expected));
  it('returns null without a score or a usable threshold', () => {
    expect(riskCategory(null, 0.1)).toBeNull();
    expect(riskCategory(0.5, 0)).toBeNull();
  });
});
