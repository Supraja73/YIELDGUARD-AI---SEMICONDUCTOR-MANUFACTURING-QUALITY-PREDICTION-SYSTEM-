import { ApiError } from './client';

/** Minimal runtime checks on responses that drive prominent UI. Reject malformed payloads instead of rendering guesses. */
const bad = () => new ApiError('The API returned data in an unexpected shape.');
export const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);
const numOrNull = (v: unknown) => v === null || (typeof v === 'number' && Number.isFinite(v));

export function expectPrediction(v: unknown): void {
  if (!isObj(v) || typeof v.id !== 'string' || typeof v.createdAt !== 'string' || typeof v.modelVersion !== 'string') throw bad();
  if (v.predictedClass !== 'fail' && v.predictedClass !== 'pass') throw bad();
  if (!numOrNull(v.probability) || typeof v.threshold !== 'number') throw bad();
}

export function expectEvaluation(v: unknown): void {
  if (!isObj(v) || typeof v.modelVersion !== 'string' || !isObj(v.metrics)) throw bad();
  if (v.confusion !== null && v.confusion !== undefined && !isObj(v.confusion)) throw bad();
  if (v.prCurve !== null && v.prCurve !== undefined && !isObj(v.prCurve)) throw bad();
  if (v.rocCurve !== null && v.rocCurve !== undefined && !isObj(v.rocCurve)) throw bad();
  if (v.thresholds !== null && v.thresholds !== undefined && !Array.isArray(v.thresholds)) throw bad();
}

export function expectList(v: unknown): void {
  if (!Array.isArray(v)) throw bad();
}

export function expectPage(v: unknown): void {
  if (!isObj(v) || !Array.isArray(v.items) || typeof v.total !== 'number') throw bad();
  v.items.forEach(expectPrediction);
}
