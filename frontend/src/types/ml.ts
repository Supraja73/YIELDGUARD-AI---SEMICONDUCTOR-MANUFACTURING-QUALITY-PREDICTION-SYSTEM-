/** ML-facing types. They define the expected backend interface (PROJECT_CONTRACT.md §6 and §7). */

export type PredictedClass = 'fail' | 'pass';
export type ModelStatus = 'candidate' | 'validated' | 'active' | 'experimental';
export type RiskCategory = 'low' | 'elevated' | 'high' | 'critical';

/** A metric is null when it has not been computed from labelled evaluation data. */
export interface Metrics {
  precision: number | null;
  recall: number | null;
  f1: number | null;
  prAuc: number | null;
  rocAuc: number | null;
  balancedAccuracy: number | null;
}

export interface ModelVersion {
  version: string;
  /** e.g. baseline, logistic_regression, random_forest */
  family: string;
  label: string;
  /** True for the model the team chose as the final candidate. This is not a production approval. */
  selectedFinal: boolean;
  status: ModelStatus;
  config: Record<string, string | number | boolean | null>;
  trainedAt: string | null;
  evaluatedAt: string | null;
  evaluationDatasetId: string | null;
  /** Exact feature names the model expects, in model order. */
  features: string[];
  selectedFeatures?: string[] | null;
  preprocessing: string[];
  /** Score at or above this value is classified as a predicted failure. */
  threshold: number;
  /** null means unknown. Only true means the score is a calibrated probability. */
  probabilityCalibrated: boolean | null;
  explanationSupported: boolean;
  /** Largest share of missing feature values a sample may have and still be scored. null: not stated. */
  maxMissingFraction: number | null;
  metrics: Metrics | null;
  /** Why the version is or is not validated. Present when the backend records it. */
  validationGate?: { passed: boolean; reason: string } | null;
  thresholdPolicy?: ThresholdPolicy | null;
  holdoutAccessed?: boolean | null;
}

export interface ThresholdPolicy {
  policy: string;
  costFalseNegative: number;
  costFalsePositive: number;
  assumption: string;
  selectedOn: string;
  oofRecall: number | null;
  oofPrecision: number | null;
  oofFlaggedFraction: number;
}

export interface Evaluation {
  modelVersion: string;
  datasetId: string;
  splitStrategy: string;
  evaluatedAt: string;
  sampleCount: number;
  failureCount: number;
  threshold: number;
  metrics: Metrics;
  confusion: { tn: number; fp: number; fn: number; tp: number } | null;
  prCurve: { recall: number[]; precision: number[] } | null;
  rocCurve: { fpr: number[]; tpr: number[] } | null;
  thresholds: Array<{ threshold: number; precision: number | null; recall: number | null; f1: number | null }> | null;
  holdoutAccessed?: boolean | null;
  /** Optional detail written by the training pipeline. */
  accuracy?: number | null;
  specificity?: number | null;
  classCounts?: { train: { pass: number; fail: number }; test: { pass: number; fail: number } };
  noSkillPrAuc?: number;
  confidenceIntervals95?: Record<string, [number, number] | null>;
  crossValidation?: { apMean: number; apStd: number; aucMean: number; aucStd: number; folds: number };
  calibration?: { holdOut: CalibrationSummary; outOfFold: CalibrationSummary | null; decision: { usedSigmoidCalibration: boolean; rule: string; scoresDeclaredCalibrated: boolean } | null };
  thresholdPolicy?: ThresholdPolicy;
  seed?: number;
}

export interface CalibrationSummary {
  brier: number;
  brierSkill: number | null;
  ece: number;
  logLoss: number;
  bins: Array<{ meanPredicted: number; observedFrequency: number; count: number }>;
}

export interface Contribution {
  feature: string;
  value: number | null;
  /** Signed. Positive pushes the score toward failure. */
  contribution: number;
}

export interface PredictionRequest {
  modelVersion: string;
  sampleId: string;
  datasetName: string;
  /** Model feature name to value. null marks a missing value; the model's own preprocessing handles it. */
  features: Record<string, number | null>;
  /** Only present when the user chose to attach a label supplied in their file. */
  groundTruth?: PredictedClass;
}

export interface PredictionRecord {
  id: string;
  createdAt: string;
  modelVersion: string;
  modelStatus?: ModelStatus | null;
  sampleId: string;
  datasetName: string;
  predictedClass: PredictedClass;
  /** Model score for the failure class. May not be a calibrated probability. */
  probability: number | null;
  probabilityCalibrated: boolean | null;
  threshold: number;
  riskLevel?: RiskCategory | null;
  contributions: Contribution[] | null;
  /** Verified outcome. null unless a label was actually supplied. */
  groundTruth: PredictedClass | null;
  explanationUnit?: string | null;
  explanationNote?: string | null;
  missingCount?: number | null;
  /** True for records produced by the local demo fixtures. */
  simulated?: boolean;
}

export interface PageResult<T> {
  items: T[];
  total: number;
  page: number;
  pageSize: number;
}

export interface PredictionQuery {
  q: string;
  outcome: 'all' | PredictedClass;
  model: string;
  from: string;
  to: string;
  page: number;
  pageSize: number;
}

export interface Overview {
  processedSamples: number | null;
  /** Count of predictions classified as failure. Not a count of confirmed manufacturing failures. */
  predictedFailures: number | null;
  selectedModelVersion: string | null;
  lastEvaluationAt: string | null;
  datasetQuality: { datasetId: string; rows: number; columns: number; missingFraction: number; constantSensors: number | null } | null;
  riskDistribution: Record<RiskCategory, number> | null;
  recentPredictions: PredictionRecord[];
  evaluation: { modelVersion: string; datasetId: string; metrics: Metrics } | null;
}

export interface ReferenceDistribution {
  sensor: string;
  datasetId: string;
  n: number;
  mean: number;
  std: number;
  edges: number[];
  counts: number[];
}

export interface DatasetValidation {
  id: string | null;
  valid: boolean;
  fileName: string;
  sizeBytes: number;
  rows: number;
  columns: number;
  delimiter: string;
  sensorColumns: number;
  metadataColumns: string[];
  missingCells: number;
  labelColumn: string | null;
  labelFail: number | null;
  labelPass: number | null;
  modelVersion: string | null;
  matchedFeatures: number | null;
  missingFeatures: string[];
  missingFeatureCount: number;
  extraColumns: number;
  eligibleRows: number | null;
  issues: Array<{ level: 'error' | 'warning'; code: string; message: string }>;
  stored: boolean;
}

export interface BatchSampleItem {
  sampleId: string;
  features: Record<string, number | null>;
  groundTruth?: PredictedClass;
}

export interface BatchPredictionRequest {
  modelVersion: string;
  datasetName: string;
  datasetId?: string | null;
  samples: BatchSampleItem[];
}

export interface BatchPredictionSummary {
  totalSamples: number;
  processedSamples: number;
  passCount: number;
  failCount: number;
  highRiskCount: number;
  unscorableCount: number;
  modelVersion: string;
  threshold: number;
  datasetName: string;
  analysisDate: string;
}

export interface UnscorableSample {
  sampleId: string;
  index: number;
  reason: string;
}

export interface BatchPredictionResult {
  summary: BatchPredictionSummary;
  predictions: PredictionRecord[];
  unscorable: UnscorableSample[];
}

export interface CompareModelsRequest {
  datasetName: string;
  samples: BatchSampleItem[];
}

export interface ComparedSamplePrediction {
  sampleId: string;
  predictedClass: 'fail' | 'pass';
  probability: number;
  threshold: number;
  riskLevel: string;
  missingCount: number;
}

export interface ComparedModelResult {
  modelVersion: string;
  family: string;
  label: string;
  status: ModelStatus;
  threshold: number;
  totalSamples: number;
  processedSamples: number;
  passCount: number;
  failCount: number;
  unscorableCount: number;
  processingTimeMs: number;
  predictions: ComparedSamplePrediction[];
  unscorable: UnscorableSample[];
}

export interface ComparedSampleAgreement {
  sampleId: string;
  predictions: Record<string, 'fail' | 'pass'>;
  agreement: boolean;
}

export interface CompareModelsResult {
  datasetName: string;
  totalSamples: number;
  modelsCompared: number;
  agreementPercent: number;
  agreementCount: number;
  disagreementCount: number;
  samples: ComparedSampleAgreement[];
  models: ComparedModelResult[];
  totalProcessingTimeMs: number;
}

export interface BatchRunListItem {
  datasetName: string;
  createdAt: string;
  modelVersion: string;
  sampleCount: number;
  failCount: number;
  passCount: number;
  highRiskCount: number;
}

export interface ModelComparison {
  id: string;
  name: string;
  algorithm: string;
  averagePrecision: number;
  averagePrecisionSD: number | null;
  rocAuc: number;
  rocAucSD: number | null;
  meanSelectedFeatures: number | null;
  developmentSamples: number;
  outerFolds: number;
}

export interface ModelRecommendation {
  source: string;
  primaryMetric: string;
  developmentSamples: number;
  holdoutAccessed: boolean;
  recommendation: ModelComparison;
  experimentalOnly: boolean;
  models: ModelComparison[];
  notice: string;
}

export interface RecommendDatasetRequest {
  datasetName: string;
  samples: BatchSampleItem[];
}

export interface DatasetCompatibilitySummary {
  datasetName: string;
  sampleCount: number;
  detectedFeatureCount: number;
  matchedReferenceFeatures: number;
  positionalMappingUsed: boolean;
  overallMissingFraction: number;
  maxSampleMissingFraction: number;
  constantFeatureCount: number;
  allNullFeatureCount: number;
  highMissingSampleCount: number;
}

export interface CriterionBreakdown {
  criterion: string;
  weight: number;
  rawScore: number;
  weightedScore: number;
  detail: string;
}

export interface EvaluatedModelCandidate {
  version: string;
  label: string;
  family: string;
  status: ModelStatus;
  compatible: boolean;
  exclusionReason: string | null;
  verifiedArtifact: boolean;
  rank: number;
  overallScore: number;
  historicalPerformanceScore: number;
  compatibilityScore: number;
  stabilityScore: number;
  reliabilityScore: number;
  threshold: number;
  preprocessing: string[];
  selectedFeatureCount: number;
  inputFeatureCount: number;
  matchedFeatures: number;
  missingFeatures: number;
  eligibleSamples: number;
  unscorableSamples: number;
  cvSource: string;
  metrics: {
    averagePrecision: number | null;
    averagePrecisionSD: number | null;
    rocAuc: number | null;
    rocAucSD: number | null;
    recall: number | null;
    precision: number | null;
    f1: number | null;
    balancedAccuracy: number | null;
    folds: number | null;
    inference100SamplesMs: number | null;
  };
  criteriaBreakdown: CriterionBreakdown[];
  strengths: string[];
  tradeoffs: string[];
  limitations: string[];
}

export interface AutoRecommendationResult {
  datasetProfile: DatasetCompatibilitySummary;
  holdoutAccessed: boolean;
  evaluationBasis: string;
  confidence: 'clear' | 'close_tradeoff' | 'insufficient_evidence';
  recommended: EvaluatedModelCandidate | null;
  bestHistoricalPerformance: string | null;
  bestDatasetCompatibility: string | null;
  summaryRationale: string;
  weights: Record<string, number>;
  models: EvaluatedModelCandidate[];
  notice: string;
}

