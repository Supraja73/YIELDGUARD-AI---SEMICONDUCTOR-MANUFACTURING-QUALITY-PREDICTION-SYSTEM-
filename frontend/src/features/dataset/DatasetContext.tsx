import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from 'react';
import type { BatchPredictionResult, BatchSampleItem, ModelVersion } from '@/types/ml';
import { submitBatchPrediction } from '@/api/ml';
import { autoMap, buildFeatureVector, mappingKey, mappingStatus, positionalMap, type FeatureMap } from './mapping';
import { parseDataset } from './parseDataset';
import { columnStats, type SensorStats } from './stats';
import { DatasetError, type ParsedDataset } from './types';

type Status = 'idle' | 'parsing' | 'ready' | 'error';

interface DatasetContextValue {
  status: Status;
  dataset: ParsedDataset | null;
  /** The original file, kept in memory so the user can ask the server to validate it. */
  file: File | null;
  error: string | null;
  selectedRow: number | null;
  stats: Map<number, SensorStats> | null;
  batchResult: BatchPredictionResult | null;
  isAnalyzing: boolean;
  analysisError: string | null;
  loadFile: (file: File) => Promise<void>;
  reset: () => void;
  selectRow: (row: number | null) => void;
  setBatchResult: (result: BatchPredictionResult | null) => void;
  mappingFor: (model: ModelVersion | null) => FeatureMap;
  setMapping: (model: ModelVersion, feature: string, column: string | null) => void;
  replaceMapping: (model: ModelVersion, map: FeatureMap) => void;
  runBatchAnalysis: (model: ModelVersion) => Promise<BatchPredictionResult>;
}

const Ctx = createContext<DatasetContextValue | null>(null);

export function DatasetProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<Status>('idle');
  const [dataset, setDataset] = useState<ParsedDataset | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedRow, setSelectedRow] = useState<number | null>(null);
  const [overrides, setOverrides] = useState<Record<string, FeatureMap>>({});
  const [batchResult, setBatchResult] = useState<BatchPredictionResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);

  const stats = useMemo(() => {
    if (!dataset) return null;
    const m = new Map<number, SensorStats>();
    dataset.sensorIdx.forEach((i) => m.set(i, columnStats(dataset.values[i]!)));
    return m;
  }, [dataset]);

  const loadFile = useCallback(async (file: File) => {
    setStatus('parsing');
    setError(null);
    setBatchResult(null);
    setAnalysisError(null);
    await new Promise((r) => setTimeout(r, 30));
    try {
      const ds = await parseDataset(file);
      setDataset(ds);
      setFile(file);
      setSelectedRow(null);
      setOverrides({});
      setStatus('ready');
    } catch (err) {
      setDataset(null);
      setFile(null);
      setStatus('error');
      setError(err instanceof DatasetError ? err.message : 'The file could not be processed.');
    }
  }, []);

  const reset = useCallback(() => {
    setDataset(null);
    setFile(null);
    setStatus('idle');
    setError(null);
    setSelectedRow(null);
    setOverrides({});
    setBatchResult(null);
    setAnalysisError(null);
  }, []);

  const mappingFor = useCallback((model: ModelVersion | null): FeatureMap => {
    if (!dataset || !model) return {};
    const auto = autoMap(model.features, dataset);
    const status = mappingStatus(model.features, auto, dataset);
    if (!status.complete && dataset.sensorIdx.length === model.features.length) {
      const pos = positionalMap(model.features, dataset);
      if (pos) return { ...pos, ...(overrides[mappingKey(model)] ?? {}) };
    }
    return { ...auto, ...(overrides[mappingKey(model)] ?? {}) };
  }, [dataset, overrides]);

  const setMapping = useCallback((model: ModelVersion, feature: string, column: string | null) => {
    setOverrides((prev) => {
      const key = mappingKey(model);
      const next = { ...(prev[key] ?? {}) };
      if (column) next[feature] = column; else delete next[feature];
      return { ...prev, [key]: column ? next : { ...next, [feature]: '' } };
    });
  }, []);

  const replaceMapping = useCallback((model: ModelVersion, map: FeatureMap) => setOverrides((prev) => ({ ...prev, [mappingKey(model)]: map })), []);

  const runBatchAnalysis = useCallback(async (model: ModelVersion): Promise<BatchPredictionResult> => {
    if (!dataset) throw new Error('No dataset loaded');
    setIsAnalyzing(true);
    setAnalysisError(null);
    try {
      const map = mappingFor(model);
      const nRows = dataset.rowCount;
      const samples: BatchSampleItem[] = [];

      // Look for a metadata sample ID column if present (e.g. sample_id, wafer, id)
      let idColIdx = -1;
      for (let i = 0; i < dataset.columns.length; i++) {
        const col = dataset.columns[i]!;
        if (col.kind === 'metadata' && /^(sample|wafer|lot|id|index)/i.test(col.name)) {
          idColIdx = i;
          break;
        }
      }

      for (let r = 0; r < nRows; r++) {
        const sampleId = idColIdx >= 0 && dataset.text[idColIdx]?.[r]
          ? dataset.text[idColIdx]![r]!
          : `WAFER_${String(r + 1).padStart(3, '0')}`;

        const features = buildFeatureVector(dataset, r, model, map);
        // Do not attach uploaded ground-truth labels to experimental predictions.
        const label = model.status === 'experimental' ? undefined : (dataset.target?.values?.[r] ?? undefined);

        samples.push({
          sampleId,
          features,
          ...(label ? { groundTruth: label } : {}),
        });
      }

      const result = await submitBatchPrediction({
        modelVersion: model.version,
        datasetName: file?.name || 'dataset.csv',
        samples,
      });

      setBatchResult(result);
      return result;
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Batch analysis failed.';
      setAnalysisError(msg);
      throw err;
    } finally {
      setIsAnalyzing(false);
    }
  }, [dataset, file, mappingFor]);

  const value = useMemo<DatasetContextValue>(() => ({
    status,
    dataset,
    file,
    error,
    selectedRow,
    stats,
    batchResult,
    isAnalyzing,
    analysisError,
    loadFile,
    reset,
    selectRow: setSelectedRow,
    setBatchResult,
    mappingFor,
    setMapping,
    replaceMapping,
    runBatchAnalysis,
  }), [
    status,
    dataset,
    file,
    error,
    selectedRow,
    stats,
    batchResult,
    isAnalyzing,
    analysisError,
    loadFile,
    reset,
    mappingFor,
    setMapping,
    replaceMapping,
    runBatchAnalysis,
  ]);

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useDataset(): DatasetContextValue {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error('useDataset must be used inside DatasetProvider');
  return ctx;
}
