import { isDemoMode } from '@/demo/demoMode';
import { demoEvaluation, demoModels, demoOverview, demoPredict, demoPrediction, demoPredictions, demoReference } from '@/demo/demoData';
import type {
  AutoRecommendationResult,
  BatchPredictionRequest,
  BatchPredictionResult,
  CompareModelsRequest,
  CompareModelsResult,
  BatchRunListItem,
  DatasetValidation,
  Evaluation,
  ModelRecommendation,
  ModelVersion,
  Overview,
  PageResult,
  PredictionQuery,
  PredictionRecord,
  PredictionRequest,
  RecommendDatasetRequest,
  ReferenceDistribution,
} from '@/types/ml';
import { ApiError, apiGet, apiPost, apiPostForm } from './client';
import { expectEvaluation, expectList, expectPage, expectPrediction } from './guards';

/** ML endpoints (PROJECT_CONTRACT.md §6). Each returns real API data, or simulated fixtures only when demo mode is on. */

export async function getModelRecommendation(
  signal?: AbortSignal,
): Promise<ModelRecommendation> {
  if (isDemoMode()) {
    throw new ApiError(
      'Experimental model recommendations require live API mode.',
      501,
    );
  }

  return apiGet<ModelRecommendation>('/models/recommendation', signal);
}
export async function recommendModelForDataset(
  req: RecommendDatasetRequest,
  signal?: AbortSignal,
): Promise<AutoRecommendationResult> {
  if (isDemoMode()) {
    throw new ApiError('Auto model recommendation requires live API mode.', 501);
  }
  return apiPost<AutoRecommendationResult>('/models/recommend', req, signal);
}

export async function listModels(signal?: AbortSignal): Promise<ModelVersion[]> {
  if (isDemoMode()) return demoModels();

  const data = await apiGet<ModelVersion[]>('/models', signal);
  expectList(data);
  return data;
}

export async function listExperimentalModels(signal?: AbortSignal): Promise<ModelVersion[]> {
  if (isDemoMode()) return [];
  const data = await apiGet<ModelVersion[]>('/models/experiments', signal);
  expectList(data);
  return data;
}
export async function getEvaluation(version: string, signal?: AbortSignal): Promise<Evaluation> {
  if (isDemoMode()) return demoEvaluation(version);
  const data = await apiGet<Evaluation>(`/models/${encodeURIComponent(version)}/evaluation`, signal);
  expectEvaluation(data);
  return data;
}

export async function submitPrediction(req: PredictionRequest, signal?: AbortSignal): Promise<PredictionRecord> {
  if (isDemoMode()) return demoPredict(req);
  const data = await apiPost<PredictionRecord>('/predictions', req, signal);
  expectPrediction(data);
  return data;
}

export async function submitBatchPrediction(req: BatchPredictionRequest, signal?: AbortSignal): Promise<BatchPredictionResult> {
  return apiPost<BatchPredictionResult>('/predictions/batch', req, signal);
}

export async function compareAllModels(req: CompareModelsRequest, signal?: AbortSignal): Promise<CompareModelsResult> {
  if (isDemoMode()) {
    throw new ApiError('Compare All Models requires live API mode.', 501);
  }
  return apiPost<CompareModelsResult>('/predictions/batch/compare', req, signal);
}

export async function listBatchRuns(signal?: AbortSignal): Promise<BatchRunListItem[]> {
  return apiGet<BatchRunListItem[]>('/predictions/batches', signal);
}

export async function getBatchByDataset(datasetName: string, modelVersion?: string, signal?: AbortSignal): Promise<BatchPredictionResult> {
  const p = new URLSearchParams({ dataset_name: datasetName });
  if (modelVersion) p.set('model_version', modelVersion);
  return apiGet<BatchPredictionResult>(`/predictions/batch-by-dataset?${p.toString()}`, signal);
}

export async function listPredictions(q: PredictionQuery, signal?: AbortSignal): Promise<PageResult<PredictionRecord>> {
  if (isDemoMode()) return demoPredictions(q);
  const params = new URLSearchParams({ page: String(q.page), pageSize: String(q.pageSize) });
  if (q.q.trim()) params.set('q', q.q.trim());
  if (q.outcome !== 'all') params.set('outcome', q.outcome);
  if (q.model !== 'all') params.set('model', q.model);
  if (q.from) params.set('from', q.from);
  if (q.to) params.set('to', q.to);
  const data = await apiGet<PageResult<PredictionRecord>>(`/predictions?${params.toString()}`, signal);
  expectPage(data);
  return data;
}

export async function getPrediction(id: string, signal?: AbortSignal): Promise<PredictionRecord> {
  if (isDemoMode()) return demoPrediction(id);
  const data = await apiGet<PredictionRecord>(`/predictions/${encodeURIComponent(id)}`, signal);
  expectPrediction(data);
  return data;
}

export async function getOverview(signal?: AbortSignal): Promise<Overview> {
  if (isDemoMode()) return demoOverview();
  return apiGet<Overview>('/overview', signal);
}

export async function getReference(sensor: string, modelVersion: string, signal?: AbortSignal): Promise<ReferenceDistribution> {
  if (isDemoMode()) return demoReference(sensor);
  return apiGet<ReferenceDistribution>(`/sensors/${encodeURIComponent(sensor)}/reference?model=${encodeURIComponent(modelVersion)}`, signal);
}

/** Server-side check of a CSV against a model's schema. The file is analysed in memory by the API and not stored. */
export async function validateDataset(file: File, modelVersion: string, signal?: AbortSignal): Promise<DatasetValidation> {
  if (isDemoMode()) throw new ApiError('Server-side validation is not simulated in demo mode.', 501);
  const form = new FormData();
  form.append('file', file);
  form.append('modelVersion', modelVersion);
  return apiPostForm<DatasetValidation>('/datasets/validate', form, signal);
}
