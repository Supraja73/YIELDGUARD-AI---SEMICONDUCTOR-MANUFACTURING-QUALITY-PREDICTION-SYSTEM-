import { useMemo } from 'react';
import { CartesianGrid, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip as RTooltip, XAxis, YAxis } from 'recharts';
import { getEvaluation } from '@/api/ml';
import { PageHeader } from '@/components/layout';
import { ConfusionMatrix } from '@/components/ml/ConfusionMatrix';
import { EvaluationDetails } from '@/components/ml/EvaluationDetails';
import { MetricsSummary } from '@/components/ml/MetricsSummary';
import { ModelStatusBadge } from '@/components/ml/ModelStatusBadge';
import wf from '@/components/ml/Workflow.module.css';
import { AccessibleChart, Badge, Callout, ChartPanel, DataTable, ErrorState, SelectField, Skeleton } from '@/components/ui';
import { AXIS_PROPS, CHART, ChartTooltip } from '@/components/ui/chartTheme';
import { getRoute } from '@/config/routes';
import { useDemoMode } from '@/demo/demoMode';
import { useApiResource } from '@/hooks/useApiResource';
import { useAllModels, useSelectedModel } from '@/hooks/useModels';
import type { TableColumn } from '@/types';
import type { Evaluation, ModelVersion } from '@/types/ml';
import { formatPercent, formatTimestamp } from '@/utils/format';
import styles from './AnalyticsPage.module.css';

const f3 = (v: number | null | undefined) => (v === null || v === undefined ? 'Not evaluated' : v.toFixed(3));

function Charts({ ev }: { ev: Evaluation }) {
  const prData = useMemo(() => (ev.prCurve ? ev.prCurve.recall.map((r, i) => ({ recall: r, precision: ev.prCurve?.precision[i] ?? null })) : []), [ev]);
  const rocData = useMemo(() => (ev.rocCurve ? ev.rocCurve.fpr.map((x, i) => ({ fpr: x, tpr: ev.rocCurve?.tpr[i] ?? null })) : []), [ev]);
  const prevalence = ev.sampleCount > 0 ? ev.failureCount / ev.sampleCount : null;
  const cm = ev.confusion;
  const opFpr = cm && cm.fp + cm.tn > 0 ? cm.fp / (cm.fp + cm.tn) : null;
  const thr = ev.thresholds ?? [];
  const grid = <CartesianGrid stroke={CHART.grid} strokeDasharray="2 4" />;

  return (
    <div className={styles.grid}>
      <ChartPanel title="Confusion matrix" description={`At threshold ${ev.threshold.toFixed(3)}`}>
        {cm ? <ConfusionMatrix {...cm} /> : <p className={wf.muted}>Not available in this evaluation report.</p>}
      </ChartPanel>

      <ChartPanel title="Precision-recall curve" description="Primary view for imbalanced failure detection">
        {prData.length === 0 ? <p className={wf.muted}>Not available in this evaluation report.</p> : (
        <AccessibleChart
          summary={`Precision-recall curve with ${prData.length} points. Area under the curve is ${f3(ev.metrics.prAuc)}. A model with no skill would sit at precision ${prevalence === null ? 'equal to the failure rate' : prevalence.toFixed(3)}.`}
          legend={[{ label: 'Model', swatch: 'teal' }, { label: 'No-skill (failure rate)', swatch: 'muted' }, { label: 'Operating point', swatch: 'warn' }]}
          table={{ caption: 'Precision-recall points', headers: ['Recall', 'Precision'], rows: prData.map((p) => [p.recall.toFixed(3), p.precision === null ? '—' : p.precision.toFixed(3)]) }}
        >
          <ResponsiveContainer>
            <LineChart data={prData} margin={{ left: 0, right: 12, top: 8, bottom: 20 }}>
              {grid}
              <XAxis type="number" dataKey="recall" domain={[0, 1]} {...AXIS_PROPS} label={{ value: 'Recall', position: 'insideBottom', offset: -8, fill: CHART.muted, fontSize: 11 }} />
              <YAxis type="number" domain={[0, 1]} {...AXIS_PROPS} width={36} />
              {prevalence !== null ? <ReferenceLine y={prevalence} stroke={CHART.axis} strokeDasharray="4 4" /> : null}
              {ev.metrics.recall !== null && ev.metrics.precision !== null ? <ReferenceDot x={ev.metrics.recall} y={ev.metrics.precision} r={5} fill={CHART.warn} stroke="none" /> : null}
              <RTooltip content={<ChartTooltip labelFormat={(l) => `Recall ${Number(l).toFixed(3)}`} />} />
              <Line type="stepAfter" dataKey="precision" name="Precision" stroke={CHART.teal} strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </AccessibleChart>
        )}
      </ChartPanel>

      <ChartPanel title="ROC curve" description="Secondary view; can look optimistic when failures are rare">
        {rocData.length === 0 ? <p className={wf.muted}>Not available in this evaluation report.</p> : (
        <AccessibleChart
          summary={`ROC curve with ${rocData.length} points. Area under the curve is ${f3(ev.metrics.rocAuc)}. The diagonal is a model that guesses.`}
          legend={[{ label: 'Model', swatch: 'blue' }, { label: 'Chance', swatch: 'muted' }, { label: 'Operating point', swatch: 'warn' }]}
          table={{ caption: 'ROC points', headers: ['False positive rate', 'True positive rate'], rows: rocData.map((p) => [p.fpr.toFixed(3), p.tpr === null ? '—' : p.tpr.toFixed(3)]) }}
        >
          <ResponsiveContainer>
            <LineChart data={rocData} margin={{ left: 0, right: 12, top: 8, bottom: 20 }}>
              {grid}
              <XAxis type="number" dataKey="fpr" domain={[0, 1]} {...AXIS_PROPS} label={{ value: 'False positive rate', position: 'insideBottom', offset: -8, fill: CHART.muted, fontSize: 11 }} />
              <YAxis type="number" domain={[0, 1]} {...AXIS_PROPS} width={36} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke={CHART.axis} strokeDasharray="4 4" />
              {opFpr !== null && ev.metrics.recall !== null ? <ReferenceDot x={opFpr} y={ev.metrics.recall} r={5} fill={CHART.warn} stroke="none" /> : null}
              <RTooltip content={<ChartTooltip labelFormat={(l) => `FPR ${Number(l).toFixed(3)}`} />} />
              <Line type="stepAfter" dataKey="tpr" name="True positive rate" stroke={CHART.blue} strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </AccessibleChart>
        )}
      </ChartPanel>

      <ChartPanel title="Threshold comparison" description="How precision, recall, and F1 trade off as the decision threshold moves">
        {thr.length === 0 ? <p className={wf.muted}>No threshold sweep was provided.</p> : (
          <AccessibleChart
            summary={`Line chart of precision, recall and F1 for ${thr.length} thresholds from ${thr[0]?.threshold} to ${thr[thr.length - 1]?.threshold}. The current threshold is ${ev.threshold.toFixed(3)}.`}
            legend={[{ label: 'Precision', swatch: 'teal' }, { label: 'Recall', swatch: 'blue' }, { label: 'F1', swatch: 'warn' }]}
            table={{ caption: 'Threshold sweep', headers: ['Threshold', 'Precision', 'Recall', 'F1'], rows: thr.map((t) => [t.threshold.toFixed(4), f3(t.precision), f3(t.recall), f3(t.f1)]) }}
          >
            <ResponsiveContainer>
              <LineChart data={thr} margin={{ left: 0, right: 12, top: 8, bottom: 20 }}>
                {grid}
                <XAxis type="number" dataKey="threshold" domain={['dataMin', 'dataMax']} tickFormatter={(v: number) => v.toFixed(3)} {...AXIS_PROPS} label={{ value: 'Decision threshold', position: 'insideBottom', offset: -8, fill: CHART.muted, fontSize: 11 }} />
                <YAxis type="number" domain={[0, 1]} {...AXIS_PROPS} width={36} />
                <ReferenceLine x={ev.threshold} stroke={CHART.warn} strokeDasharray="3 3" />
                <RTooltip content={<ChartTooltip labelFormat={(l) => `Threshold ${Number(l).toFixed(4)}`} />} />
                <Line type="monotone" dataKey="precision" name="Precision" stroke={CHART.teal} strokeWidth={2} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="recall" name="Recall" stroke={CHART.blue} strokeWidth={2} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="f1" name="F1" stroke={CHART.warn} strokeWidth={2} dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </AccessibleChart>
        )}
      </ChartPanel>
    </div>
  );
}

export default function AnalyticsPage() {
  const route = getRoute('analytics');
  const demo = useDemoMode();
  const { data: list, loading: modelsLoading, error: modelsError, reload } = useAllModels();
  const { model, select } = useSelectedModel(list);
  const version = model?.version ?? null;
  const { state: ev, reload: reloadEv } = useApiResource((s) => (version ? getEvaluation(version, s) : Promise.reject(new Error('no model'))), [version, demo]);

  const header = <PageHeader title={route.title} summary={route.summary} />;
  if (modelsLoading && !list?.length) return <>{header}<Skeleton height="14rem" label="Loading models" /></>;
  if (modelsError && !list?.length) return <>{header}<ErrorState title="Models could not be loaded" description={modelsError} onRetry={reload} /></>;
  if (!model || !list) {
    return <>{header}<ChartPanel title="Evaluation" empty={{ title: 'Evaluation not available', description: 'No model registry or evaluation results can be reached. Every metric on this page must come from labelled evaluation data, so nothing is shown. Expected: GET /api/models and GET /api/models/{version}/evaluation.' }} /></>;
  }

  const rows = list;
  const cmpColumns: TableColumn<ModelVersion>[] = [
    { key: 'm', header: 'Model', render: (m) => (<span>{m.label}{m.selectedFinal ? <> <Badge tone="info">Final candidate</Badge></> : null}</span>) },
    { key: 'v', header: 'Version', mono: true, render: (m) => m.version },
    { key: 's', header: 'Status', render: (m) => <ModelStatusBadge status={m.status} /> },
    { key: 'pr', header: 'PR-AUC', mono: true, align: 'right', render: (m) => f3(m.metrics?.prAuc) },
    { key: 'p', header: 'Failure precision', mono: true, align: 'right', render: (m) => f3(m.metrics?.precision) },
    { key: 'r', header: 'Failure recall', mono: true, align: 'right', render: (m) => f3(m.metrics?.recall) },
    { key: 'f', header: 'F1', mono: true, align: 'right', render: (m) => f3(m.metrics?.f1) },
    { key: 'roc', header: 'ROC-AUC', mono: true, align: 'right', render: (m) => f3(m.metrics?.rocAuc) },
    { key: 'ba', header: 'Balanced acc.', mono: true, align: 'right', render: (m) => f3(m.metrics?.balancedAccuracy) },
  ];

  return (
    <>
      {header}
      <div className={wf.stack} style={{ gap: 'var(--yg-space-5)' }}>
        <div className={styles.picker}>
          <SelectField label="Model version" value={model.version} options={list.map((m) => ({ value: m.version, label: `${m.version} · ${m.label}` }))} onChange={select} />
          <ModelStatusBadge status={model.status} />
        </div>

        {ev.status === 'loading' ? <Skeleton height="18rem" label="Loading evaluation" /> : null}
        {ev.status === 'error' ? <ErrorState title="Evaluation could not be loaded" description={ev.message} onRetry={reloadEv} /> : null}
        {ev.status === 'unavailable' ? (
          <ChartPanel title="Evaluation" empty={{ title: 'Not evaluated', description: `No evaluation exists for ${model.version} (${ev.reason}). Metrics are shown only when computed from labelled evaluation data.` }} />
        ) : null}

        {ev.status === 'ready' ? (
          <>
            <ChartPanel compact title="Evaluation provenance" description="Where these numbers come from">
              <dl className={wf.metrics}>
                <div><dt className={wf.faint}>Model version</dt><dd className="mono" style={{ margin: 0 }}>{ev.data.modelVersion}</dd></div>
                <div><dt className={wf.faint}>Evaluation dataset</dt><dd className="mono" style={{ margin: 0 }}>{ev.data.datasetId}</dd></div>
                <div><dt className={wf.faint}>Split strategy</dt><dd style={{ margin: 0 }}>{ev.data.splitStrategy}</dd></div>
                <div><dt className={wf.faint}>Evaluated (UTC)</dt><dd className="mono" style={{ margin: 0 }}>{formatTimestamp(ev.data.evaluatedAt)}</dd></div>
                <div><dt className={wf.faint}>Samples</dt><dd className="mono" style={{ margin: 0 }}>{ev.data.sampleCount.toLocaleString()} ({ev.data.failureCount.toLocaleString()} failures)</dd></div>
              </dl>
            </ChartPanel>

            <Callout title="Why accuracy is not the headline">
              <p>Failures are {formatPercent(ev.data.failureCount / ev.data.sampleCount)} of this evaluation set. A model that always predicts pass would be about {formatPercent(1 - ev.data.failureCount / ev.data.sampleCount)} accurate while catching no failures. PR-AUC, failure precision and failure recall lead for that reason.</p>
            </Callout>

            <ChartPanel title="Failure-class performance" description={`Threshold ${ev.data.threshold.toFixed(3)}`}>
              <MetricsSummary metrics={ev.data.metrics} />
            </ChartPanel>

            <Charts ev={ev.data} />

            <ChartPanel title="Uncertainty, threshold policy and calibration" description="How far to trust these numbers">
              <EvaluationDetails ev={ev.data} />
            </ChartPanel>
          </>
        ) : null}

        <ChartPanel title="Model comparison" description="Baseline, logistic regression, random forest, and the final candidate, where results exist">
          <DataTable caption="Model comparison" columns={cmpColumns} rows={rows} rowKey={(m) => m.version} empty={{ title: 'No models', description: 'No model results to compare.' }} />
          <p className={wf.faint} style={{ marginTop: 'var(--yg-space-3)' }}>Metrics come from each model's own recorded evaluation. They are comparable only if the evaluation datasets and split strategies match; check Models for each version's dataset.</p>
        </ChartPanel>
      </div>
    </>
  );
}
