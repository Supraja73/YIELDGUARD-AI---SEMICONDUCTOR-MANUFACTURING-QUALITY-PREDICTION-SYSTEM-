import { useState, useRef, type ChangeEvent, type DragEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { compareAllModels, getModelRecommendation, recommendModelForDataset } from '@/api/ml';
import type { AutoRecommendationResult, CompareModelsResult } from '@/types/ml';
import { useApiResource } from '@/hooks/useApiResource';
import { buildFeatureVector } from '@/features/dataset/mapping';
import {
  Activity,
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  Loader2,
  RefreshCw,
  Sparkles,
  UploadCloud,
} from 'lucide-react';
import { Badge, Button, Callout } from '@/components/ui';
import { ModelStatusBadge } from '@/components/ml/ModelStatusBadge';
import { useDataset } from '@/features/dataset/DatasetContext';
import { mappingStatus } from '@/features/dataset/mapping';
import { useAllModels, useSelectedModel } from '@/hooks/useModels';
import styles from './AnalyzePage.module.css';

export default function AnalyzePage() {
  const navigate = useNavigate();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [selectionMode, setSelectionMode] = useState<'manual' | 'auto'>('manual');
  const [comparison, setComparison] = useState<CompareModelsResult | null>(null);
  const [isComparing, setIsComparing] = useState(false);
  const [comparisonError, setComparisonError] = useState<string | null>(null);
  const [autoRec, setAutoRec] = useState<AutoRecommendationResult | null>(null);
  const [isRecommending, setIsRecommending] = useState(false);
  const [autoRecError, setAutoRecError] = useState<string | null>(null);
  const { state: recommendationState } = useApiResource(getModelRecommendation, []);

  const {
    dataset,
    file,
    status,
    error,
    loadFile,
    reset,
    mappingFor,
    runBatchAnalysis,
    isAnalyzing,
    analysisError,
  } = useDataset();

  const {
    data: allModels,
    production: productionModels,
    experimental: experimentalModels,
    loading: modelsLoading,
  } = useAllModels();
  const modelsReady = !modelsLoading && (allModels?.length ?? 0) > 0;
  const { model, select } = useSelectedModel(allModels);
  const map = mappingFor(model);
  const statusCheck = model && dataset ? mappingStatus(model.features, map, dataset) : null;
  const isCompatible = statusCheck ? statusCheck.complete : false;

  const buildUploadSamples = (includeGroundTruth: boolean) => {
    if (!dataset) return [];
    const referenceModel = model ?? allModels?.[0];
    if (!referenceModel) return [];
    const refMap = mappingFor(referenceModel);

    let idColIdx = -1;
    for (let i = 0; i < dataset.columns.length; i++) {
      if (
        dataset.columns[i]!.kind === 'metadata' &&
        /^(sample|wafer|lot|id|index)/i.test(dataset.columns[i]!.name)
      ) {
        idColIdx = i;
        break;
      }
    }

    return Array.from({ length: dataset.rowCount }, (_, r) => {
      const sampleId =
        idColIdx >= 0 && dataset.text[idColIdx]?.[r]
          ? dataset.text[idColIdx]![r]!
          : `WAFER_${String(r + 1).padStart(3, '0')}`;

      const features = buildFeatureVector(dataset, r, referenceModel, refMap);
      const label = includeGroundTruth ? dataset.target?.values?.[r] : undefined;

      return {
        sampleId,
        features,
        ...(label ? { groundTruth: label } : {}),
      };
    });
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const droppedFile = e.dataTransfer.files[0];
    if (droppedFile) void loadFile(droppedFile);
  };

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const chosenFile = e.target.files?.[0];
    if (chosenFile) void loadFile(chosenFile);
  };

  const handleStartAnalysis = async () => {
    if (!model || !dataset) return;
    try {
      await runBatchAnalysis(model);
      navigate('/results');
    } catch {
      // Error handled via analysisError in context
    }
  };

  const handleRecommendModel = async () => {
    if (!dataset || !allModels?.length) return;
    setIsRecommending(true);
    setAutoRecError(null);
    try {
      const samples = buildUploadSamples(false);
      const result = await recommendModelForDataset({
        datasetName: file?.name || dataset.fileName || 'dataset.csv',
        samples,
      });
      setAutoRec(result);
    } catch (err) {
      setAutoRecError(err instanceof Error ? err.message : 'Model recommendation failed.');
    } finally {
      setIsRecommending(false);
    }
  };

  const handleCompareModels = async () => {
    if (!dataset || !allModels?.length) return;

    setIsComparing(true);
    setComparisonError(null);
    setComparison(null);

    try {
      const samples = buildUploadSamples(true);
      const result = await compareAllModels({
        datasetName: file?.name || dataset.fileName || 'dataset.csv',
        samples,
      });

      setComparison(result);
    } catch (err) {
      setComparisonError(err instanceof Error ? err.message : 'Model comparison failed.');
    } finally {
      setIsComparing(false);
    }
  };

  return (
    <div className={styles.root}>
      <header className={styles.header}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--yg-space-2)' }}>
          <Badge variant="info">STEP 1 OF 2</Badge>
          <span style={{ color: 'var(--yg-text-muted)', fontSize: 'var(--yg-text-xs)', fontFamily: 'var(--yg-font-mono)' }}>
            AUTOMATIC PREPROCESSING & BATCH INFERENCE
          </span>
        </div>
        <h1 className={styles.title}>Analyze Manufacturing Data</h1>
        <p className={styles.subtitle}>
          Upload raw semiconductor sensor readings from your fabrication or metrology line.
          Missing values, feature scaling, and model scoring are processed automatically in the background.
        </p>
      </header>
      {/* Model Selection & Auto Recommendation Mode */}
      {modelsReady && model && (
        <section className={styles.card} style={{ marginBottom: 'var(--yg-space-4)' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '12px' }}>
            <div>
              <span className={styles.cardTitle} style={{ display: 'block' }}>
                Prediction Mode & Model Selection
              </span>
              <span style={{ fontSize: 'var(--yg-text-xs)', color: 'var(--yg-text-muted)' }}>
                Choose a model manually or let YieldGuard AI evaluate all {allModels?.length ?? 0} verified models against your uploaded dataset.
              </span>
            </div>
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              <Button
                variant={selectionMode === 'manual' ? 'primary' : 'secondary'}
                onClick={() => setSelectionMode('manual')}
              >
                Manual Model Selection
              </Button>
              <Button
                variant={selectionMode === 'auto' ? 'primary' : 'secondary'}
                onClick={() => {
                  setSelectionMode('auto');
                  if (dataset && !autoRec && !isRecommending) {
                    void handleRecommendModel();
                  }
                }}
              >
                <Sparkles size={14} /> Let YieldGuard AI Choose
              </Button>
            </div>
          </div>

          {selectionMode === 'manual' ? (
            <div style={{ marginTop: '14px' }}>
              <label
                htmlFor="analyze-model-selector"
                style={{ fontSize: 'var(--yg-text-xs)', color: 'var(--yg-text-muted)', fontWeight: 600 }}
              >
                Select Prediction Model ({productionModels.length} Production, {experimentalModels.length} Experimental)
              </label>

              <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap', marginTop: '8px' }}>
                <select
                  id="analyze-model-selector"
                  value={model.version}
                  onChange={(event) => select(event.target.value)}
                  style={{
                    flex: '1 1 320px',
                    maxWidth: '460px',
                    padding: '10px 12px',
                    borderRadius: '8px',
                    border: '1px solid var(--yg-border)',
                    background: 'var(--yg-surface)',
                    color: 'var(--yg-text)',
                    font: 'inherit',
                  }}
                >
                  <optgroup label="Production Models">
                    {productionModels.map((item) => (
                      <option key={item.version} value={item.version}>
                        {item.label} ({item.status}) — {item.version}
                      </option>
                    ))}
                  </optgroup>
                  {experimentalModels.length > 0 && (
                    <optgroup label="Experimental Models (Development Only)">
                      {experimentalModels.map((item) => (
                        <option key={item.version} value={item.version}>
                          {item.label} (experimental) — {item.version}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>

                <ModelStatusBadge status={model.status} />
                <Badge variant="idle">
                  {model.selectedFeatures?.length
                    ? `${model.selectedFeatures.length} selected / ${model.features.length} input features`
                    : `${model.features.length} features`}
                </Badge>
                <Badge variant="idle">Threshold: {model.threshold.toFixed(4)}</Badge>
              </div>

              {model.status === 'experimental' ? (
                <div style={{ marginTop: '12px' }}>
                  <Callout variant="warn" title="Experimental Deep Learning Model Selected">
                    {model.label} ({model.version}) is a development-only neural network evaluated on cross-validation folds (holdout not accessed).
                    Scores are uncalibrated, feature-level SHAP explanations are unavailable, and uploaded labels are not attached as evaluation outcomes.
                  </Callout>
                </div>
              ) : (
                <p className={styles.subtitle} style={{ marginTop: '10px' }}>
                  {model.label} will be used for dataset compatibility checks, batch inference, and results persistence.
                </p>
              )}
            </div>
          ) : (
            <div style={{ marginTop: '14px', display: 'flex', flexDirection: 'column', gap: '12px' }}>
              {!dataset ? (
                <Callout variant="info" title="Upload a Dataset First">
                  Upload a manufacturing sensor CSV below so YieldGuard AI can inspect missingness, schema alignment, and constant sensors before recommending a model.
                </Callout>
              ) : (
                <div style={{ display: 'flex', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
                  <Button
                    variant="primary"
                    onClick={() => void handleRecommendModel()}
                    disabled={isRecommending}
                  >
                    {isRecommending ? (
                      <>
                        <Loader2 size={14} className="spin" /> Analyzing Dataset & Scoring Models...
                      </>
                    ) : (
                      <>
                        <Sparkles size={14} /> {autoRec ? 'Re-run Auto Recommendation' : 'Analyze & Recommend Best Model'}
                      </>
                    )}
                  </Button>
                  <span style={{ fontSize: 'var(--yg-text-xs)', color: 'var(--yg-text-muted)' }}>
                    Currently selected model for scoring: <strong>{model.label}</strong> (<span className="mono">{model.version}</span>)
                  </span>
                </div>
              )}

              {autoRecError && (
                <Callout variant="error" title="Auto Recommendation Error">
                  {autoRecError}
                </Callout>
              )}

              {autoRec && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '14px', padding: '14px', borderRadius: '8px', border: '1px solid var(--yg-line)', background: 'var(--yg-raised)' }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '8px' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                      <Badge variant={autoRec.confidence === 'clear' ? 'ok' : autoRec.confidence === 'close_tradeoff' ? 'warn' : 'crit'}>
                        {autoRec.confidence === 'clear'
                          ? 'CLEAR RECOMMENDATION'
                          : autoRec.confidence === 'close_tradeoff'
                          ? 'CLOSE TRADE-OFF'
                          : 'INSUFFICIENT EVIDENCE'}
                      </Badge>
                      {autoRec.recommended && <ModelStatusBadge status={autoRec.recommended.status} />}
                      <span style={{ fontSize: 'var(--yg-text-xs)', color: 'var(--yg-text-muted)', fontFamily: 'var(--yg-font-mono)' }}>
                        HOLDOUT ACCESSED: {autoRec.holdoutAccessed ? 'YES' : 'NO (DEV CV ONLY)'}
                      </span>
                    </div>
                    {autoRec.recommended && (
                      <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                        <Button
                          variant="primary"
                          onClick={() => select(autoRec.recommended!.version)}
                        >
                          {model.version === autoRec.recommended.version
                            ? `Accepted (${autoRec.recommended.label})`
                            : `Accept Recommendation (${autoRec.recommended.label})`}
                        </Button>
                        <Button
                          variant="secondary"
                          onClick={() => setSelectionMode('manual')}
                        >
                          Choose Another Model
                        </Button>
                      </div>
                    )}
                  </div>

                  <p style={{ margin: 0, fontSize: 'var(--yg-text-sm)', lineHeight: 1.5 }}>
                    {autoRec.summaryRationale}
                  </p>

                  {/* Dataset Profile Metrics */}
                  <div className={styles.metaGrid}>
                    <div className={styles.metaBox}>
                      <span className={styles.metaLabel}>Uploaded Samples</span>
                      <span className={styles.metaVal}>{autoRec.datasetProfile.sampleCount}</span>
                    </div>
                    <div className={styles.metaBox}>
                      <span className={styles.metaLabel}>Matched Features</span>
                      <span className={styles.metaVal}>
                        {autoRec.datasetProfile.matchedReferenceFeatures} / {autoRec.datasetProfile.detectedFeatureCount}
                      </span>
                    </div>
                    <div className={styles.metaBox}>
                      <span className={styles.metaLabel}>Missing Values</span>
                      <span className={styles.metaVal}>{(autoRec.datasetProfile.overallMissingFraction * 100).toFixed(2)}%</span>
                    </div>
                    <div className={styles.metaBox}>
                      <span className={styles.metaLabel}>Constant / All-NullCols</span>
                      <span className={styles.metaVal}>
                        {autoRec.datasetProfile.constantFeatureCount} / {autoRec.datasetProfile.allNullFeatureCount}
                      </span>
                    </div>
                  </div>

                  {autoRec.recommended && (
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '10px', fontSize: 'var(--yg-text-xs)' }}>
                      <div style={{ padding: '10px', borderRadius: '6px', background: 'var(--yg-surface)', border: '1px solid var(--yg-line)' }}>
                        <strong>Multi-Criteria Distinction</strong>
                        <div style={{ marginTop: 4, color: 'var(--yg-text-muted)' }}>
                          <div>Best Overall: <span className="mono">{autoRec.recommended.version}</span></div>
                          <div>Best Historical Dev CV: <span className="mono">{autoRec.bestHistoricalPerformance ?? 'N/A'}</span></div>
                          <div>Best Dataset Fit: <span className="mono">{autoRec.bestDatasetCompatibility ?? 'N/A'}</span></div>
                        </div>
                      </div>
                      <div style={{ padding: '10px', borderRadius: '6px', background: 'var(--yg-surface)', border: '1px solid var(--yg-line)' }}>
                        <strong>Strengths & Trade-offs</strong>
                        <ul style={{ margin: '4px 0 0 16px', padding: 0, color: 'var(--yg-text-muted)' }}>
                          {autoRec.recommended.strengths.map((s) => <li key={s}>{s}</li>)}
                          {autoRec.recommended.tradeoffs.map((t) => <li key={t}>{t}</li>)}
                          {autoRec.recommended.limitations.map((l) => <li key={l}>{l}</li>)}
                        </ul>
                      </div>
                    </div>
                  )}

                  {/* Full 7-model comparison matrix */}
                  <details>
                    <summary style={{ cursor: 'pointer', fontWeight: 600, fontSize: 'var(--yg-text-sm)' }}>
                      View multi-criteria ranking across all {autoRec.models.length} models (weights: 38% Dev CV, 22% Compatibility, 20% Operating Trade-off, 10% Stability, 10% Reliability)
                    </summary>
                    <div className={styles.tableWrap} style={{ marginTop: 10 }}>
                      <table className={styles.table}>
                        <thead>
                          <tr>
                            <th>Rank</th>
                            <th>Model</th>
                            <th>Status</th>
                            <th>Score</th>
                            <th>Dev AP (SD)</th>
                            <th>Dev AUC</th>
                            <th>OOF Recall / Prec</th>
                            <th>Scorable</th>
                            <th>Action</th>
                          </tr>
                        </thead>
                        <tbody>
                          {autoRec.models.map((m) => (
                            <tr key={m.version}>
                              <td>#{m.rank}</td>
                              <td>
                                <strong>{m.label}</strong>
                                <div className="mono" style={{ fontSize: '0.7rem', color: 'var(--yg-text-muted)' }}>
                                  {m.selectedFeatureCount} features
                                </div>
                              </td>
                              <td><ModelStatusBadge status={m.status} /></td>
                              <td>{m.compatible ? `${m.overallScore.toFixed(1)}/100` : 'Excluded'}</td>
                              <td>
                                {m.metrics.averagePrecision != null
                                  ? `${m.metrics.averagePrecision.toFixed(4)}${m.metrics.averagePrecisionSD != null ? ` (±${m.metrics.averagePrecisionSD.toFixed(3)})` : ''}`
                                  : 'N/A'}
                              </td>
                              <td>{m.metrics.rocAuc != null ? m.metrics.rocAuc.toFixed(4) : 'N/A'}</td>
                              <td>
                                {m.metrics.recall != null ? `${(m.metrics.recall * 100).toFixed(1)}%` : 'N/A'}
                                {' / '}
                                {m.metrics.precision != null ? `${(m.metrics.precision * 100).toFixed(1)}%` : 'N/A'}
                              </td>
                              <td>
                                {m.eligibleSamples}/{autoRec.datasetProfile.sampleCount}
                                {m.exclusionReason ? (
                                  <div style={{ fontSize: '0.7rem', color: 'var(--yg-crit)' }}>{m.exclusionReason}</div>
                                ) : null}
                              </td>
                              <td>
                                {m.compatible ? (
                                  <Button
                                    variant={model.version === m.version ? 'primary' : 'secondary'}
                                    onClick={() => select(m.version)}
                                    style={{ fontSize: '0.72rem', padding: '4px 8px' }}
                                  >
                                    {model.version === m.version ? 'Selected' : 'Use'}
                                  </Button>
                                ) : (
                                  'Unavailable'
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </details>

                  <p style={{ margin: 0, fontSize: 'var(--yg-text-xs)', color: 'var(--yg-text-faint)' }}>
                    {autoRec.notice}
                  </p>
                </div>
              )}
            </div>
          )}
        </section>
      )}
      {/* Download Template Banner */}
      <div className={styles.templateBanner}>
        <div className={styles.templateBannerText}>
          <FileSpreadsheet size={18} color="var(--yg-teal)" />
          <span>Need a verified test file? Download the standard 590-sensor SECOM format:</span>
        </div>
        <a
          href="/secom_sample_template.csv"
          download="secom_sample_template.csv"
          className={styles.downloadLink}
        >
          <Download size={13} />
          Download Sample Template (.csv)
        </a>
      </div>

      <div className={styles.grid}>
        {/* Upload Card */}
        <section className={styles.card}>
          <div className={styles.cardHeader}>
            <h2 className={styles.cardTitle}>
              <UploadCloud size={18} color="var(--yg-teal)" />
              1. Upload Manufacturing Dataset
            </h2>
            {file && (
              <Button variant="ghost" onClick={reset} style={{ fontSize: 'var(--yg-text-xs)' }}>
                <RefreshCw size={13} />
                Upload different file
              </Button>
            )}
          </div>

          {!file ? (
            <div
              className={`${styles.dropzone} ${isDragging ? styles.dropzoneDragging : ''}`}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              aria-label="Upload manufacturing dataset CSV"
            >
              <UploadCloud size={40} color="var(--yg-teal)" />
              <div className={styles.dropTitle}>Drag & drop your CSV file here, or browse</div>
              <div className={styles.dropHint}>
                Supports CSV formats with 590 semiconductor sensor columns (UCI SECOM standard)
              </div>
              <Button variant="secondary" type="button" onClick={() => fileInputRef.current?.click()}>
                Browse File
              </Button>
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv"
                className={styles.fileInput}
                onChange={handleFileChange}
              />
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--yg-space-4)' }}>
              {/* File Metadata Overview */}
              <div className={styles.metaGrid}>
                <div className={styles.metaBox}>
                  <span className={styles.metaLabel}>File Name</span>
                  <span className={styles.metaVal} style={{ fontSize: 'var(--yg-text-sm)', wordBreak: 'break-all' }}>
                    {dataset?.fileName || file.name}
                  </span>
                </div>
                <div className={styles.metaBox}>
                  <span className={styles.metaLabel}>Total Samples</span>
                  <span className={styles.metaVal}>{dataset?.rowCount.toLocaleString()}</span>
                </div>
                <div className={styles.metaBox}>
                  <span className={styles.metaLabel}>Sensor Features</span>
                  <span className={styles.metaVal}>{dataset?.sensorIdx.length}</span>
                </div>
                <div className={styles.metaBox}>
                  <span className={styles.metaLabel}>Compatibility</span>
                  <span className={styles.metaVal} style={{ fontSize: 'var(--yg-text-base)' }}>
                    {isCompatible ? (
                      <span style={{ color: 'var(--yg-ok)', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                        <CheckCircle2 size={16} /> 100% Ready
                      </span>
                    ) : (
                      <span style={{ color: 'var(--yg-warn)', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                        <AlertCircle size={16} /> Partial Map
                      </span>
                    )}
                  </span>
                </div>
              </div>

              {/* Status Alert */}
              {isCompatible ? (
                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--yg-space-2)', color: 'var(--yg-ok)', fontSize: 'var(--yg-text-sm)' }}>
                  <CheckCircle2 size={16} />
                  <span>
                    Verified: All {model?.features.length ?? 590} required sensor features matched with model schema{' '}
                    <strong>{model?.version}</strong>.
                  </span>
                </div>
              ) : statusCheck && statusCheck.unmappedFeatures.length > 0 ? (
                <Callout variant="warn" title="Schema Attention">
                  {statusCheck.unmappedFeatures.length} expected sensor columns were not found by name.
                  If your dataset has no headers or different sensor aliases, they are mapped positionally to the model.
                </Callout>
              ) : null}

              {/* Dataset Sample Preview */}
              {dataset && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--yg-space-2)' }}>
                  <div style={{ fontSize: 'var(--yg-text-xs)', color: 'var(--yg-text-muted)', fontFamily: 'var(--yg-font-mono)' }}>
                    PREVIEW: FIRST {Math.min(5, dataset.rowCount)} MANUFACTURING SAMPLES
                  </div>
                  <div className={styles.tableWrap}>
                    <table className={styles.table}>
                      <thead>
                        <tr>
                          <th>Sample ID</th>
                          {dataset.columns.slice(0, 10).map((col, idx) => (
                            <th key={idx}>{col.name}</th>
                          ))}
                          {dataset.columns.length > 10 && <th>+{dataset.columns.length - 10} more sensors</th>}
                        </tr>
                      </thead>
                      <tbody>
                        {Array.from({ length: Math.min(5, dataset.rowCount) }, (_, rIdx) => (
                          <tr key={rIdx}>
                            <td style={{ color: 'var(--yg-teal)', fontWeight: 600 }}>
                              WAFER_{String(rIdx + 1).padStart(3, '0')}
                            </td>
                            {dataset.columns.slice(0, 10).map((_col, cIdx) => {
                              const val = dataset.values[cIdx]?.[rIdx];
                              return (
                                <td key={cIdx}>
                                  {val !== undefined && val !== null && !isNaN(val) ? val.toFixed(4) : 'NaN'}
                                </td>
                              );
                            })}
                            {dataset.columns.length > 10 && <td style={{ color: 'var(--yg-text-faint)' }}>...</td>}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Action Button */}
              <div className={styles.actionRow}>
                <div>
                  {isAnalyzing ? (
                    <div className={styles.progressBox}>
                      <Loader2 size={18} className="spin" />
                      <span>Analyzing {dataset?.rowCount} manufacturing samples with {model?.version}...</span>
                    </div>
                  ) : (
                    <div style={{ color: 'var(--yg-text-muted)', fontSize: 'var(--yg-text-xs)' }}>
                      Active Model: <strong>{model?.label}</strong> (Threshold: {model?.threshold.toFixed(4)})
                    </div>
                  )}
                </div>

                <button
                  type="button"
                  className={styles.analyzeBtn}
                  onClick={handleStartAnalysis}
                  disabled={isAnalyzing || !dataset || !model}
                >
                  {isAnalyzing ? (
                    <>
                      <Loader2 size={18} className="spin" />
                      Analyzing...
                    </>
                  ) : (
                    <>
                      <Activity size={18} />
                      Analyze Manufacturing Samples
                      <ArrowRight size={16} />
                    </>
                  )}
                </button>

                <button
                  type="button"
                  className={styles.analyzeBtn}
                  onClick={handleCompareModels}
                  disabled={isComparing || isAnalyzing || !dataset || !modelsReady}
                >
                  {isComparing ? (
                    <>
                      <Loader2 size={18} className="spin" />
                      Comparing Models...
                    </>
                  ) : (
                    <>
                      <Activity size={18} />
                      Compare All Models
                    </>
                  )}
                </button>
              </div>

              {comparisonError && (
                <Callout variant="error" title="Comparison Failed">
                  {comparisonError}
                </Callout>
              )}

              {comparison && (
                <section className={styles.card} style={{ marginTop: 20 }}>
                  <div className={styles.cardHeader}>
                    <h2 className={styles.cardTitle}>Multi-Model Comparison ({comparison.modelsCompared} Models)</h2>
                    <Button
                      variant="secondary"
                      onClick={() => {
                        const rows = [['Sample ID', 'Model Version', 'Model', 'Status', 'Prediction', 'Failure Probability', 'Threshold', 'Risk']];
                        comparison.models.forEach((m) => {
                          m.predictions.forEach((pred) => rows.push([
                            pred.sampleId, m.modelVersion, m.label, m.status, pred.predictedClass,
                            String(pred.probability), String(pred.threshold), pred.riskLevel,
                          ]));
                        });
                        const csv = rows.map((row) =>
                          row.map((v) => '"' + String(v).replace(/"/g, '""') + '"').join(',')
                        ).join('\n');
                        const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8;' }));
                        const link = document.createElement('a');
                        link.href = url;
                        link.download = 'yieldguard-model-comparison.csv';
                        link.click();
                        URL.revokeObjectURL(url);
                      }}
                    >
                      <Download size={14} /> Download CSV
                    </Button>
                  </div>

                  <div className={styles.metaGrid}>
                    <div className={styles.metaBox}>
                      <span className={styles.metaLabel}>Models Compared</span>
                      <span className={styles.metaVal}>{comparison.modelsCompared}</span>
                    </div>
                    <div className={styles.metaBox}>
                      <span className={styles.metaLabel}>Samples</span>
                      <span className={styles.metaVal}>{comparison.totalSamples}</span>
                    </div>
                    <div className={styles.metaBox}>
                      <span className={styles.metaLabel}>Model Agreement</span>
                      <span className={styles.metaVal}>{comparison.agreementPercent.toFixed(1)}%</span>
                    </div>
                    <div className={styles.metaBox}>
                      <span className={styles.metaLabel}>Total Processing</span>
                      <span className={styles.metaVal}>{comparison.totalProcessingTimeMs.toFixed(1)} ms</span>
                    </div>
                  </div>

                  <div className={styles.tableWrap} style={{ marginTop: 16 }}>
                    <table className={styles.table}>
                      <thead>
                        <tr>
                          <th>Model</th>
                          <th>Status</th>
                          <th>Threshold</th>
                          <th>PASS</th>
                          <th>FAIL</th>
                          <th>Unscorable</th>
                          <th>Processing Time</th>
                        </tr>
                      </thead>
                      <tbody>
                        {comparison.models.map((m) => (
                          <tr key={m.modelVersion}>
                            <td>{m.label}</td>
                            <td><ModelStatusBadge status={m.status} /></td>
                            <td className="mono">{m.threshold.toFixed(4)}</td>
                            <td>{m.passCount}</td>
                            <td>{m.failCount}</td>
                            <td>{m.unscorableCount}</td>
                            <td>{m.processingTimeMs.toFixed(1)} ms</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <details style={{ marginTop: 16 }}>
                    <summary style={{ cursor: 'pointer', fontWeight: 600 }}>
                      View sample-level predictions and failure probabilities
                    </summary>
                    <p className={styles.subtitle} style={{ marginTop: 10 }}>
                      Showing the first 100 samples. Probabilities represent predicted failure risk.
                    </p>
                    <div className={styles.tableWrap} style={{ marginTop: 12 }}>
                      <table className={styles.table}>
                        <thead>
                          <tr>
                            <th>Sample ID</th>
                            {comparison.models.map((m) => (
                              <th key={m.modelVersion}>{m.label}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {(comparison.models[0]?.predictions ?? []).slice(0, 100).map((sample) => (
                            <tr key={sample.sampleId}>
                              <td>{sample.sampleId}</td>
                              {comparison.models.map((m) => {
                                const prediction = m.predictions.find(
                                  (item) => item.sampleId === sample.sampleId
                                );
                                return (
                                  <td key={m.modelVersion}>
                                    {prediction
                                      ? `${prediction.predictedClass.toUpperCase()} (${(prediction.probability * 100).toFixed(1)}%)`
                                      : 'Unscorable'}
                                  </td>
                                );
                              })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </details>

                  <p className={styles.subtitle} style={{ marginTop: 12 }}>
                    Agreement ({comparison.agreementCount} agreed, {comparison.disagreementCount} disagreed) is calculated across models that produced valid predictions for each sample (minimum 2 scored models).
                    Model agreement is NOT a measurement of prediction accuracy.
                  </p>
                </section>
              )}

              {recommendationState.status === 'ready' && (
                <section className={styles.card} style={{ marginTop: 20 }}>
                  <div className={styles.cardHeader}>
                    <h2 className={styles.cardTitle}>Experimental ML & Deep Learning Benchmarks</h2>
                  </div>
                  <p className={styles.subtitle}>
                    Development-only cross-validation results. These experiments are not deployed
                    production models and have not used the holdout set.
                  </p>
                  <div className={styles.tableWrap} style={{ marginTop: 16 }}>
                    <table className={styles.table}>
                      <thead>
                        <tr>
                          <th>Experiment</th>
                          <th>Algorithm</th>
                          <th>Average Precision</th>
                          <th>ROC-AUC</th>
                          <th>AP SD</th>
                          <th>Features</th>
                          <th>Folds</th>
                        </tr>
                      </thead>
                      <tbody>
                        {recommendationState.data.models.map((item) => (
                          <tr key={item.id}>
                            <td>{item.name}</td>
                            <td>{item.algorithm}</td>
                            <td>{item.averagePrecision.toFixed(4)}</td>
                            <td>{item.rocAuc.toFixed(4)}</td>
                            <td>{item.averagePrecisionSD?.toFixed(4) ?? '—'}</td>
                            <td>{item.meanSelectedFeatures ?? '—'}</td>
                            <td>{item.outerFolds}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <p className={styles.subtitle} style={{ marginTop: 12 }}>
                    {recommendationState.data.notice}
                    {' '}Development samples: {recommendationState.data.developmentSamples}.
                    {' '}Holdout accessed: No.
                  </p>
                </section>
              )}

              {analysisError && (
                <Callout variant="error" title="Analysis Failed">
                  {analysisError}
                </Callout>
              )}
            </div>
          )}

          {status === 'error' && error && (
            <Callout variant="error" title="Upload Error">
              {error}
            </Callout>
          )}
        </section>
      </div>
    </div>
  );
}
