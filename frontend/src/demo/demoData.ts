/**
 * SIMULATED DEMO DATA. Everything here is generated locally from a seeded random generator.
 * No model was trained, no evaluation was run, and no manufacturing records exist behind these numbers.
 * Metrics are computed from synthetic scores so the interface shows internally consistent values.
 */
import { ApiError } from '@/api/client';
import { riskCategory } from '@/features/risk/riskPolicy';
import type { Contribution, Evaluation, Metrics, ModelVersion, Overview, PageResult, PredictedClass, PredictionQuery, PredictionRecord, PredictionRequest, ReferenceDistribution, RiskCategory } from '@/types/ml';

function rng(seed: number) {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(r() || 1e-9)) * Math.cos(2 * Math.PI * r());
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const hash = (s: string) => { let h = 2166136261; for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619); return h >>> 0; };
const sleep = (ms: number) => new Promise((res) => setTimeout(res, ms));
const iso = (daysAgo: number) => new Date(Date.now() - daysAgo * 86400000).toISOString();

export const DEMO_FEATURES = Array.from({ length: 40 }, (_, i) => `feature_${String(i + 1).padStart(3, '0')}`);
const N = 1567;
const FAILS = 104;

const labels: number[] = (() => {
  const r = rng(11);
  const y = new Array<number>(N).fill(0);
  let placed = 0;
  while (placed < FAILS) { const i = Math.floor(r() * N); if (y[i] === 0) { y[i] = 1; placed++; } }
  return y;
})();

function scores(sep: number, seed: number): number[] {
  if (sep === 0) return labels.map(() => FAILS / N);
  const r = rng(seed);
  return labels.map((y) => sigmoid(-2.7 + sep * y + 0.9 * gauss(r)));
}

function atThreshold(s: number[], t: number) {
  let tp = 0, fp = 0, tn = 0, fn = 0;
  s.forEach((v, i) => {
    const pred = v >= t;
    if (labels[i] === 1) pred ? tp++ : fn++;
    else pred ? fp++ : tn++;
  });
  const precision = tp + fp ? tp / (tp + fp) : null;
  const recall = tp + fn ? tp / (tp + fn) : null;
  const f1 = precision !== null && recall !== null && precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : precision === null ? null : 0;
  const tnr = tn + fp ? tn / (tn + fp) : 0;
  return { tp, fp, tn, fn, precision, recall, f1, balancedAccuracy: ((recall ?? 0) + tnr) / 2 };
}

function curves(s: number[]) {
  const order = s.map((_, i) => i).sort((a, b) => (s[b] ?? 0) - (s[a] ?? 0));
  const pos = FAILS, neg = N - FAILS;
  const roc: Array<[number, number]> = [[0, 0]];
  const pr: Array<[number, number]> = [[0, 1]];
  let tp = 0, fp = 0, ap = 0, prevRecall = 0;
  order.forEach((idx, k) => {
    if (labels[idx] === 1) tp++; else fp++;
    const next = order[k + 1];
    if (next === undefined || s[next] !== s[idx]) {
      const recall = tp / pos, precision = tp / (tp + fp);
      roc.push([fp / neg, recall]);
      pr.push([recall, precision]);
      ap += (recall - prevRecall) * precision;
      prevRecall = recall;
    }
  });
  let auc = 0;
  for (let i = 1; i < roc.length; i++) { const a = roc[i - 1]!, b = roc[i]!; auc += ((b[0] - a[0]) * (a[1] + b[1])) / 2; }
  const thin = <T,>(a: T[]) => { const step = Math.max(1, Math.floor(a.length / 120)); return a.filter((_, i) => i % step === 0 || i === a.length - 1); };
  return { roc: thin(roc), pr: thin(pr), auc, ap };
}

interface DemoModelDef { version: string; family: string; label: string; sep: number; seed: number; threshold: number; status: ModelVersion['status']; final: boolean; config: ModelVersion['config']; trainedDaysAgo: number }
const DEFS: DemoModelDef[] = [
  { version: 'demo-0.1.0', family: 'baseline', label: 'Baseline (majority class)', sep: 0, seed: 1, threshold: 0.5, status: 'candidate', final: false, config: { strategy: 'most_frequent' }, trainedDaysAgo: 12 },
  { version: 'demo-0.2.0', family: 'logistic_regression', label: 'Logistic regression', sep: 0.8, seed: 2, threshold: 0.15, status: 'candidate', final: false, config: { C: 1.0, penalty: 'l2', class_weight: 'balanced', max_iter: 1000 }, trainedDaysAgo: 9 },
  { version: 'demo-0.3.0', family: 'random_forest', label: 'Random forest', sep: 1.1, seed: 3, threshold: 0.12, status: 'validated', final: false, config: { n_estimators: 300, max_depth: null, class_weight: 'balanced_subsample', min_samples_leaf: 2 }, trainedDaysAgo: 6 },
  { version: 'demo-0.4.0', family: 'random_forest', label: 'Random forest (tuned, final candidate)', sep: 1.25, seed: 4, threshold: 0.1, status: 'active', final: true, config: { n_estimators: 500, max_depth: 14, class_weight: 'balanced_subsample', min_samples_leaf: 3 }, trainedDaysAgo: 3 },
];

const scoreCache = new Map<string, number[]>();
const scoresOf = (d: DemoModelDef) => { let s = scoreCache.get(d.version); if (!s) { s = scores(d.sep, d.seed * 101); scoreCache.set(d.version, s); } return s; };

function metricsOf(d: DemoModelDef): Metrics {
  const s = scoresOf(d);
  const m = atThreshold(s, d.threshold);
  const c = curves(s);
  return { precision: m.precision, recall: m.recall, f1: m.f1, prAuc: c.ap, rocAuc: c.auc, balancedAccuracy: m.balancedAccuracy };
}

const toModel = (d: DemoModelDef): ModelVersion => ({
  version: d.version, family: d.family, label: d.label, selectedFinal: d.final, status: d.status, config: d.config,
  trainedAt: iso(d.trainedDaysAgo), evaluatedAt: iso(d.trainedDaysAgo - 1), evaluationDatasetId: 'demo-simulated-holdout',
  features: DEMO_FEATURES,
  preprocessing: ['Median imputation, fitted on the training split', 'Standard scaling, fitted on the training split', 'Constant columns removed, fitted on the training split'],
  threshold: d.threshold, probabilityCalibrated: d.family === 'baseline' ? null : false, explanationSupported: d.family === 'random_forest',
  maxMissingFraction: 0.3, metrics: metricsOf(d),
});

export async function demoModels(): Promise<ModelVersion[]> { await sleep(250); return DEFS.map(toModel); }

export async function demoEvaluation(version: string): Promise<Evaluation> {
  await sleep(350);
  const d = DEFS.find((x) => x.version === version);
  if (!d) throw new ApiError('No evaluation exists for this model version.', 404);
  const s = scoresOf(d);
  const m = atThreshold(s, d.threshold);
  const c = curves(s);
  return {
    modelVersion: d.version, datasetId: 'demo-simulated-holdout', splitStrategy: 'Stratified hold-out (simulated)', evaluatedAt: iso(d.trainedDaysAgo - 1),
    sampleCount: N, failureCount: FAILS, threshold: d.threshold, metrics: metricsOf(d),
    confusion: { tn: m.tn, fp: m.fp, fn: m.fn, tp: m.tp },
    prCurve: { recall: c.pr.map((p) => p[0]), precision: c.pr.map((p) => p[1]) },
    rocCurve: { fpr: c.roc.map((p) => p[0]), tpr: c.roc.map((p) => p[1]) },
    thresholds: Array.from({ length: 19 }, (_, i) => { const t = 0.05 + i * 0.05; const a = atThreshold(s, t); return { threshold: +t.toFixed(2), precision: a.precision, recall: a.recall, f1: a.f1 }; }),
  };
}

function weight(feature: string): number { return ((hash(feature) % 2000) / 1000 - 1); }

function scoreSample(features: Record<string, number | null>) {
  const entries = Object.entries(features).filter((e): e is [string, number] => e[1] !== null && Number.isFinite(e[1]));
  const parts: Contribution[] = entries.map(([feature, value]) => ({ feature, value, contribution: weight(feature) * Math.tanh(value / (Math.abs(value) + 1)) * 0.35 }));
  const total = parts.reduce((a, p) => a + p.contribution, 0);
  return { score: sigmoid(-2.4 + total), parts };
}

const history: PredictionRecord[] = (() => {
  const r = rng(77);
  const modelPick = DEFS.slice(1);
  return Array.from({ length: 57 }, (_, i) => {
    const d = modelPick[Math.floor(r() * modelPick.length)]!;
    const score = Math.min(0.98, sigmoid(-2.6 + 1.1 * (r() < 0.12 ? 1 : 0) + 0.9 * gauss(r)));
    const cls: PredictedClass = score >= d.threshold ? 'fail' : 'pass';
    const withTruth = i % 7 === 0;
    return {
      id: `demo-${String(i + 1).padStart(4, '0')}`, createdAt: iso(r() * 30), modelVersion: d.version, sampleId: String(1 + Math.floor(r() * N)), datasetName: 'demo-upload.csv',
      predictedClass: cls, probability: score, probabilityCalibrated: false, threshold: d.threshold,
      contributions: d.family === 'random_forest' ? DEMO_FEATURES.slice(0, 8).map((f) => ({ feature: f, value: +(gauss(r)).toFixed(3), contribution: +((cls === 'fail' ? 0.4 : -0.2) * gauss(r) * 0.3).toFixed(4) })) : null,
      groundTruth: withTruth ? (r() < 0.5 ? cls : cls === 'fail' ? 'pass' : 'fail') : null, simulated: true,
    };
  }).sort((a, b) => b.createdAt.localeCompare(a.createdAt));
})();

export async function demoPredict(req: PredictionRequest): Promise<PredictionRecord> {
  await sleep(900);
  const d = DEFS.find((x) => x.version === req.modelVersion);
  if (!d) throw new ApiError('Unknown model version.', 422);
  const { score, parts } = scoreSample(req.features);
  const record: PredictionRecord = {
    id: `demo-${String(history.length + 1).padStart(4, '0')}`, createdAt: new Date().toISOString(), modelVersion: d.version, sampleId: req.sampleId, datasetName: req.datasetName,
    predictedClass: score >= d.threshold ? 'fail' : 'pass', probability: score, probabilityCalibrated: false, threshold: d.threshold,
    contributions: d.family === 'random_forest' ? parts.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)).slice(0, 8) : null,
    groundTruth: req.groundTruth ?? null, simulated: true,
  };
  history.unshift(record);
  return record;
}

export async function demoPredictions(q: PredictionQuery): Promise<PageResult<PredictionRecord>> {
  await sleep(200);
  const needle = q.q.trim().toLowerCase();
  const rows = history.filter((h) =>
    (!needle || h.id.toLowerCase().includes(needle) || h.sampleId.toLowerCase().includes(needle) || h.datasetName.toLowerCase().includes(needle)) &&
    (q.outcome === 'all' || h.predictedClass === q.outcome) && (q.model === 'all' || h.modelVersion === q.model) &&
    (!q.from || h.createdAt.slice(0, 10) >= q.from) && (!q.to || h.createdAt.slice(0, 10) <= q.to));
  return { items: rows.slice((q.page - 1) * q.pageSize, q.page * q.pageSize), total: rows.length, page: q.page, pageSize: q.pageSize };
}

export async function demoPrediction(id: string): Promise<PredictionRecord> {
  await sleep(150);
  const rec = history.find((h) => h.id === id);
  if (!rec) throw new ApiError('Prediction not found.', 404);
  return rec;
}

export async function demoOverview(): Promise<Overview> {
  await sleep(250);
  const active = DEFS.find((d) => d.final)!;
  const dist: Record<RiskCategory, number> = { low: 0, elevated: 0, high: 0, critical: 0 };
  history.forEach((h) => { const c = riskCategory(h.probability, h.threshold); if (c) dist[c]++; });
  return {
    processedSamples: history.length, predictedFailures: history.filter((h) => h.predictedClass === 'fail').length, selectedModelVersion: active.version,
    lastEvaluationAt: iso(active.trainedDaysAgo - 1),
    datasetQuality: { datasetId: 'demo-simulated-holdout', rows: N, columns: DEMO_FEATURES.length, missingFraction: 0.045, constantSensors: 3 },
    riskDistribution: dist, recentPredictions: history.slice(0, 5), evaluation: { modelVersion: active.version, datasetId: 'demo-simulated-holdout', metrics: metricsOf(active) },
  };
}

export async function demoReference(sensor: string): Promise<ReferenceDistribution> {
  await sleep(150);
  const h = hash(sensor);
  const mean = ((h % 400) - 200) / 10, std = 1 + (h % 50) / 10;
  const edges = Array.from({ length: 31 }, (_, i) => mean - 4 * std + (i * 8 * std) / 30);
  const n = 1253;
  const counts = edges.slice(0, -1).map((e, i) => { const m = (e + (edges[i + 1] ?? e)) / 2; return Math.round(n * Math.exp(-0.5 * ((m - mean) / std) ** 2) * (8 / 30) / Math.sqrt(2 * Math.PI)); });
  return { sensor, datasetId: 'demo-simulated-reference', n, mean, std, edges, counts };
}
