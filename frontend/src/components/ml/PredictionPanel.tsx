import { useEffect, useMemo } from 'react';
import { Loader2, Play } from 'lucide-react';
import { Badge, Button, Callout, ErrorState, SelectField, Skeleton } from '@/components/ui';
import { useDataset } from '@/features/dataset/DatasetContext';
import { buildFeatureVector, mappingStatus, rowEligibility } from '@/features/dataset/mapping';
import type { Resource } from '@/hooks/useApiResource';
import { usePrediction } from '@/hooks/usePrediction';
import type { ModelVersion } from '@/types/ml';
import { useState } from 'react';
import { formatPercent } from '@/utils/format';
import { ModelStatusBadge } from './ModelStatusBadge';
import { PredictionResult } from './PredictionResult';
import wf from './Workflow.module.css';

interface Props {
  models: Resource<ModelVersion[]>;
  model: ModelVersion | null;
  onSelectVersion: (v: string) => void;
  onReloadModels: () => void;
}

export function PredictionPanel({ models, model, onSelectVersion, onReloadModels }: Props) {
  const { dataset: ds, selectedRow, mappingFor } = useDataset();
  const { state, run, reset } = usePrediction();
  const [attachLabel, setAttachLabel] = useState(false);
  const pending = state.status === 'pending';

  // A result belongs to one sample and model; clear it when either changes.
  useEffect(() => { reset(); setAttachLabel(false); }, [selectedRow, model?.version, reset]);

  const map = mappingFor(model);
  const check = useMemo(() => {
    if (!model) return { reasons: ['No model is available.'], eligibility: null };
    const reasons: string[] = [];
    if (!ds) reasons.push('Upload a dataset.');
    else if (selectedRow === null) reasons.push('Select one row in the table.');
    let eligibility = null;
    if (ds) {
      const status = mappingStatus(model.features, map, ds);
      if (!status.complete) reasons.push('Complete the feature mapping.');
      else if (selectedRow !== null) {
        eligibility = rowEligibility(ds, selectedRow, model, map);
        if (!eligibility.eligible && eligibility.reason) reasons.push(eligibility.reason);
      }
    }
    return { reasons, eligibility };
  }, [model, ds, selectedRow, map]);

  const label = ds?.target && selectedRow !== null ? ds.target.values[selectedRow] ?? null : null;

  const onRun = () => {
    if (!model || !ds || selectedRow === null || check.reasons.length > 0) return;
    void run({
      modelVersion: model.version,
      sampleId: String(selectedRow + 1),
      datasetName: ds.fileName,
      features: buildFeatureVector(ds, selectedRow, model, map),
      ...(attachLabel && label ? { groundTruth: label } : {}),
    });
  };

  if (models.status === 'loading') return <div className={wf.stack}><Skeleton height="2.4rem" label="Loading models" /><Skeleton height="6rem" label="Loading model details" /></div>;
  if (models.status === 'error') return <ErrorState title="Models could not be loaded" description={models.message} onRetry={onReloadModels} />;
  if (models.status === 'unavailable' || !model) {
    return (
      <div className={wf.stack}>
        <Callout tone="warn" title="Model not yet available">
          <p>{models.status === 'unavailable' ? 'The model registry endpoint is not available.' : 'The model registry is empty.'} No predictions can be made until a trained model is registered. Nothing here is a placeholder result.</p>
          <p>Expected: <code>GET /api/models</code> returning model versions with their feature lists (see PROJECT_CONTRACT.md). A simulated demo can be switched on in Settings for interface review.</p>
        </Callout>
        <Button onClick={onReloadModels}>Check again</Button>
      </div>
    );
  }

  const all = models.data;
  return (
    <div className={wf.stack}>
      <SelectField
        label="Model version"
        value={model.version}
        options={all.map((m) => ({ value: m.version, label: `${m.version} · ${m.label}` }))}
        onChange={onSelectVersion}
        disabled={pending}
      />
      <div className={wf.row}>
        <ModelStatusBadge status={model.status} />
        <Badge mono>threshold {model.threshold.toFixed(3)}</Badge>
        <Badge>{model.probabilityCalibrated === true ? 'Calibrated score' : model.probabilityCalibrated === false ? 'Uncalibrated score' : 'Calibration unknown'}</Badge>
      </div>

      <section aria-labelledby="sample-summary" className={wf.stack}>
        <h3 id="sample-summary" className={wf.h3}>Selected sample</h3>
        {ds && selectedRow !== null ? (
          <dl className={wf.kv}>
            <dt>Row</dt><dd>{selectedRow + 1}</dd>
            <dt>File</dt><dd>{ds.fileName}</dd>
            <dt>Missing features</dt><dd>{check.eligibility?.missingFraction != null ? formatPercent(check.eligibility.missingFraction) : '—'}</dd>
            <dt>Eligible</dt><dd>{check.eligibility ? (check.eligibility.eligible ? 'Yes' : 'No') : '—'}</dd>
            {ds.target ? (<><dt>Label in file</dt><dd>{label === 'fail' ? 'Fail' : label === 'pass' ? 'Pass' : 'Not labelled'}</dd></>) : null}
          </dl>
        ) : <p className={wf.muted}>No sample selected.</p>}
        {label ? (
          <label className={wf.muted} style={{ display: 'flex', gap: 'var(--yg-space-2)', alignItems: 'flex-start' }}>
            <input type="checkbox" checked={attachLabel} disabled={pending} onChange={(e) => setAttachLabel(e.target.checked)} style={{ marginTop: 4, accentColor: 'var(--yg-teal)' }} />
            <span>Save the label from my file with this prediction as a verified outcome. Leave unchecked to store the prediction only.</span>
          </label>
        ) : null}
      </section>

      <div className={wf.stack}>
        <Button variant="primary" onClick={onRun} disabled={pending || check.reasons.length > 0} icon={pending ? <Loader2 size={14} className="yg-spin" /> : <Play size={14} />} aria-busy={pending}>
          {pending ? 'Running analysis…' : 'Run failure analysis'}
        </Button>
        {check.reasons.length > 0 && !pending ? <ul className={wf.list} aria-label="Why the analysis cannot run yet">{check.reasons.map((r) => (<li key={r}>{r}</li>))}</ul> : null}
        <p role="status" className="visually-hidden">{pending ? 'Running failure analysis' : state.status === 'success' ? 'Analysis complete' : ''}</p>
      </div>

      {state.status === 'error' ? (
        <Callout tone="crit" title={state.unavailable ? 'Prediction service unavailable' : 'The analysis could not be completed'} alert>
          <p>{state.message}</p>
          {state.unavailable ? <p>Expected: <code>POST /api/predictions</code>. No result was produced and nothing was saved.</p> : <p>Check the selected sample and model, then try again.</p>}
        </Callout>
      ) : null}

      {state.status === 'success' ? <PredictionResult record={state.record} model={all.find((m) => m.version === state.record.modelVersion) ?? null} /> : null}
    </div>
  );
}
