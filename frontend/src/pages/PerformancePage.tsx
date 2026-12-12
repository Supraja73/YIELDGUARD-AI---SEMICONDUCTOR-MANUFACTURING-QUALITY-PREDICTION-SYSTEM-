import { useEffect, useState } from 'react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Badge } from '@/components/ui';
import { ModelStatusBadge } from '@/components/ml/ModelStatusBadge';
import { useAllModels, useSelectedModel } from '@/hooks/useModels';
import { getEvaluation } from '@/api/ml';
import type { Evaluation, ModelVersion } from '@/types/ml';
import styles from './PerformancePage.module.css';

export default function PerformancePage() {
  const { data: allModels } = useAllModels();
  const { model, select } = useSelectedModel(allModels);
  const [evaluations, setEvaluations] = useState<Record<string, Evaluation>>({});
  const [activeCurve, setActiveCurve] = useState<'roc' | 'pr'>('roc');

  // Load evaluations for all available models to populate comparison table and selected evaluation
  useEffect(() => {
    if (!allModels?.length) return;
    let active = true;

    Promise.all(
      allModels.map((m) =>
        getEvaluation(m.version)
          .then((ev) => [m.version, ev] as const)
          .catch(() => [m.version, null] as const),
      ),
    ).then((results) => {
      if (!active) return;
      const map: Record<string, Evaluation> = {};
      for (const [v, ev] of results) {
        if (ev) map[v] = ev;
      }
      setEvaluations(map);
    });

    return () => {
      active = false;
    };
  }, [allModels]);

  const evaluation: Evaluation | null =
    (model ? evaluations[model.version] : null) ?? null;

  const tn = evaluation?.confusion?.tn ?? null;
  const fp = evaluation?.confusion?.fp ?? null;
  const fn = evaluation?.confusion?.fn ?? null;
  const tp = evaluation?.confusion?.tp ?? null;
  const totalSamples = evaluation?.sampleCount ?? 0;

  // Compute accuracy from evaluation.accuracy, or from confusion counts if available
  const accuracyValue =
    evaluation?.accuracy != null
      ? (evaluation.accuracy * 100).toFixed(1) + '%'
      : totalSamples > 0 && tn !== null && tp !== null
        ? (((tn + tp) / totalSamples) * 100).toFixed(1) + '%'
        : 'N/A';

  const precisionValue =
    evaluation?.metrics.precision != null
      ? (evaluation.metrics.precision * 100).toFixed(1) + '%'
      : 'N/A';

  const recallValue =
    evaluation?.metrics.recall != null
      ? (evaluation.metrics.recall * 100).toFixed(1) + '%'
      : 'N/A';

  const f1Value =
    evaluation?.metrics.f1 != null ? evaluation.metrics.f1.toFixed(3) : 'N/A';

  const rocAucValue =
    evaluation?.metrics.rocAuc != null ? evaluation.metrics.rocAuc.toFixed(3) : 'N/A';

  const prAucValue =
    evaluation?.metrics.prAuc != null ? evaluation.metrics.prAuc.toFixed(3) : 'N/A';

  // ROC Curve Data
  const rocData = evaluation?.rocCurve
    ? evaluation.rocCurve.fpr.map((fpr, i) => ({
        fpr: Number((fpr * 100).toFixed(1)),
        tpr: Number(((evaluation.rocCurve?.tpr[i] ?? 0) * 100).toFixed(1)),
      }))
    : [];

  // PR Curve Data
  const prData = evaluation?.prCurve
    ? evaluation.prCurve.recall.map((r, i) => ({
        recall: Number((r * 100).toFixed(1)),
        precision: Number(((evaluation.prCurve?.precision[i] ?? 0) * 100).toFixed(1)),
      }))
    : [];

  const getModelAccuracy = (m: ModelVersion): string => {
    const ev = evaluations[m.version];
    if (ev?.accuracy != null) {
      return (ev.accuracy * 100).toFixed(1) + '%';
    }
    if (ev && ev.sampleCount > 0 && ev.confusion) {
      const { tn: cTn, tp: cTp } = ev.confusion;
      return (((cTn + cTp) / ev.sampleCount) * 100).toFixed(1) + '%';
    }
    return 'N/A';
  };

  return (
    <div className={styles.root}>
      {/* Header with Model Selector */}
      <header className={styles.header}>
        <div className={styles.headerTop}>
          <div className={styles.titleGroup}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--yg-space-2)' }}>
              <h1 className={styles.title}>Model Performance</h1>
              {model && <ModelStatusBadge status={model.status} />}
              {model?.status === 'active' && <Badge tone="ok">Active</Badge>}
            </div>
            <p className={styles.subtitle}>
              Evaluation metrics and validation results for <strong>{model?.label ?? 'Model'}</strong>.
            </p>
          </div>

          {allModels && allModels.length > 0 && model && (
            <div className={styles.modelSelectWrap}>
              <label htmlFor="performance-model-select" className={styles.selectLabel}>
                Model:
              </label>
              <select
                id="performance-model-select"
                value={model.version}
                onChange={(e) => select(e.target.value)}
                className={styles.modelSelect}
              >
                {allModels.map((m) => (
                  <option key={m.version} value={m.version}>
                    {m.label} ({m.status})
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>
      </header>

      {/* 1. Compact Performance Summary */}
      <section className={styles.metricsGrid}>
        <div className={styles.metricCard}>
          <span className={styles.metricLabel}>Accuracy</span>
          <span className={styles.metricValue}>{accuracyValue}</span>
          <span className={styles.metricSub}>Hold-out samples</span>
        </div>

        <div className={styles.metricCard}>
          <span className={styles.metricLabel}>Precision</span>
          <span className={styles.metricValue} style={{ color: 'var(--yg-teal)' }}>
            {precisionValue}
          </span>
          <span className={styles.metricSub}>True failure share</span>
        </div>

        <div className={styles.metricCard}>
          <span className={styles.metricLabel}>Recall</span>
          <span className={styles.metricValue} style={{ color: 'var(--yg-ok)' }}>
            {recallValue}
          </span>
          <span className={styles.metricSub}>Detected failures</span>
        </div>

        <div className={styles.metricCard}>
          <span className={styles.metricLabel}>F1-Score</span>
          <span className={styles.metricValue}>{f1Value}</span>
          <span className={styles.metricSub}>Harmonic mean</span>
        </div>

        <div className={styles.metricCard}>
          <span className={styles.metricLabel}>ROC-AUC</span>
          <span className={styles.metricValue} style={{ color: 'var(--yg-blue)' }}>
            {rocAucValue}
          </span>
          <span className={styles.metricSub}>Discrimination power</span>
        </div>

        <div className={styles.metricCard}>
          <span className={styles.metricLabel}>PR-AUC</span>
          <span className={styles.metricValue} style={{ color: 'var(--yg-teal)' }}>
            {prAucValue}
          </span>
          <span className={styles.metricSub}>Precision-recall area</span>
        </div>
      </section>

      {/* 2. Confusion Matrix & ROC/PR Curves */}
      <div className={styles.chartsRow}>
        {/* Confusion Matrix */}
        <section className={styles.card}>
          <h2 className={styles.cardTitle}>
            <span>{model?.label ?? 'Model'} Confusion Matrix</span>
            <Badge variant="idle">N = {totalSamples}</Badge>
          </h2>

          <div className={styles.matrixGrid}>
            {tn === null || fp === null || fn === null || tp === null ? (
              <div
                style={{
                  gridColumn: '1 / -1',
                  padding: 'var(--yg-space-4)',
                  color: 'var(--yg-text-muted)',
                }}
              >
                Confusion matrix not recorded for this model.
              </div>
            ) : (
              <>
                <div />
                <div style={{ color: 'var(--yg-text-muted)', fontSize: 'var(--yg-text-xs)' }}>
                  PREDICTED PASS
                </div>
                <div style={{ color: 'var(--yg-text-muted)', fontSize: 'var(--yg-text-xs)' }}>
                  PREDICTED FAIL
                </div>

                <div
                  style={{
                    color: 'var(--yg-text-muted)',
                    fontSize: 'var(--yg-text-xs)',
                    textAlign: 'right',
                  }}
                >
                  ACTUAL PASS
                </div>
                <div className={`${styles.matrixCell} ${styles.cellTn}`}>
                  <span
                    style={{
                      fontSize: 'var(--yg-text-xl)',
                      fontWeight: 700,
                      color: 'var(--yg-teal)',
                    }}
                  >
                    {tn}
                  </span>
                  <span style={{ fontSize: '0.7rem', color: 'var(--yg-text-muted)' }}>
                    True Negative (
                    {(
                      (tn + fp > 0 ? tn / (tn + fp) : 0) * 100
                    ).toFixed(1)}
                    %)
                  </span>
                </div>
                <div className={`${styles.matrixCell} ${styles.cellFp}`}>
                  <span
                    style={{
                      fontSize: 'var(--yg-text-xl)',
                      fontWeight: 700,
                      color: 'var(--yg-warn)',
                    }}
                  >
                    {fp}
                  </span>
                  <span style={{ fontSize: '0.7rem', color: 'var(--yg-text-muted)' }}>
                    False Positive (
                    {(
                      (tn + fp > 0 ? fp / (tn + fp) : 0) * 100
                    ).toFixed(1)}
                    %)
                  </span>
                </div>

                <div
                  style={{
                    color: 'var(--yg-text-muted)',
                    fontSize: 'var(--yg-text-xs)',
                    textAlign: 'right',
                  }}
                >
                  ACTUAL FAIL
                </div>
                <div className={`${styles.matrixCell} ${styles.cellFn}`}>
                  <span
                    style={{
                      fontSize: 'var(--yg-text-xl)',
                      fontWeight: 700,
                      color: 'var(--yg-crit)',
                    }}
                  >
                    {fn}
                  </span>
                  <span style={{ fontSize: '0.7rem', color: 'var(--yg-text-muted)' }}>
                    False Negative (
                    {(
                      (fn + tp > 0 ? fn / (fn + tp) : 0) * 100
                    ).toFixed(1)}
                    %)
                  </span>
                </div>
                <div className={`${styles.matrixCell} ${styles.cellTp}`}>
                  <span
                    style={{
                      fontSize: 'var(--yg-text-xl)',
                      fontWeight: 700,
                      color: 'var(--yg-teal)',
                    }}
                  >
                    {tp}
                  </span>
                  <span style={{ fontSize: '0.7rem', color: 'var(--yg-text-muted)' }}>
                    True Positive (
                    {(
                      (fn + tp > 0 ? tp / (fn + tp) : 0) * 100
                    ).toFixed(1)}
                    %)
                  </span>
                </div>
              </>
            )}
          </div>
        </section>

        {/* ROC / PR Curve */}
        <section className={styles.card}>
          <div className={styles.cardTitle}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--yg-space-2)' }}>
              <button
                type="button"
                onClick={() => setActiveCurve('roc')}
                className={`${styles.curveToggleBtn} ${
                  activeCurve === 'roc' ? styles.curveToggleBtnActive : ''
                }`}
              >
                ROC Curve
              </button>
              <button
                type="button"
                onClick={() => setActiveCurve('pr')}
                className={`${styles.curveToggleBtn} ${
                  activeCurve === 'pr' ? styles.curveToggleBtnActive : ''
                }`}
              >
                Precision-Recall Curve
              </button>
            </div>
            <Badge variant="idle">
              {activeCurve === 'roc' ? `ROC-AUC: ${rocAucValue}` : `PR-AUC: ${prAucValue}`}
            </Badge>
          </div>

          <div className={styles.chartContainer}>
            {(activeCurve === 'roc' ? rocData.length === 0 : prData.length === 0) ? (
              <div
                style={{
                  padding: 'var(--yg-space-4)',
                  color: 'var(--yg-text-muted)',
                  fontSize: 'var(--yg-text-sm)',
                }}
              >
                Curve points not available for this model.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                {activeCurve === 'roc' ? (
                  <AreaChart
                    data={rocData}
                    margin={{ top: 10, right: 20, left: 0, bottom: 20 }}
                  >
                    <defs>
                      <linearGradient id="rocGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="var(--yg-blue)" stopOpacity={0.35} />
                        <stop offset="95%" stopColor="var(--yg-blue)" stopOpacity={0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--yg-line)" />
                    <XAxis
                      dataKey="fpr"
                      label={{
                        value: 'False Positive Rate (%)',
                        position: 'insideBottom',
                        offset: -10,
                        fill: 'var(--yg-text-muted)',
                        fontSize: 12,
                      }}
                      tick={{ fill: 'var(--yg-text-muted)', fontSize: 11 }}
                      stroke="var(--yg-line)"
                    />
                    <YAxis
                      label={{
                        value: 'True Positive Rate (%)',
                        angle: -90,
                        position: 'insideLeft',
                        fill: 'var(--yg-text-muted)',
                        fontSize: 12,
                      }}
                      tick={{ fill: 'var(--yg-text-muted)', fontSize: 11 }}
                      stroke="var(--yg-line)"
                    />
                    <Tooltip
                      contentStyle={{
                        background: 'var(--yg-surface)',
                        borderColor: 'var(--yg-line-strong)',
                        color: 'var(--yg-text)',
                      }}
                      formatter={(val: number) => [`${val}%`, 'True Positive Rate']}
                      labelFormatter={(lbl) => `FPR: ${lbl}%`}
                    />
                    <Area
                      type="monotone"
                      dataKey="tpr"
                      stroke="var(--yg-blue)"
                      strokeWidth={2}
                      fillOpacity={1}
                      fill="url(#rocGrad)"
                    />
                  </AreaChart>
                ) : (
                  <AreaChart
                    data={prData}
                    margin={{ top: 10, right: 20, left: 0, bottom: 20 }}
                  >
                    <defs>
                      <linearGradient id="prGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="var(--yg-teal)" stopOpacity={0.35} />
                        <stop offset="95%" stopColor="var(--yg-teal)" stopOpacity={0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--yg-line)" />
                    <XAxis
                      dataKey="recall"
                      label={{
                        value: 'Recall (%)',
                        position: 'insideBottom',
                        offset: -10,
                        fill: 'var(--yg-text-muted)',
                        fontSize: 12,
                      }}
                      tick={{ fill: 'var(--yg-text-muted)', fontSize: 11 }}
                      stroke="var(--yg-line)"
                    />
                    <YAxis
                      label={{
                        value: 'Precision (%)',
                        angle: -90,
                        position: 'insideLeft',
                        fill: 'var(--yg-text-muted)',
                        fontSize: 12,
                      }}
                      tick={{ fill: 'var(--yg-text-muted)', fontSize: 11 }}
                      stroke="var(--yg-line)"
                    />
                    <Tooltip
                      contentStyle={{
                        background: 'var(--yg-surface)',
                        borderColor: 'var(--yg-line-strong)',
                        color: 'var(--yg-text)',
                      }}
                      formatter={(val: number) => [`${val}%`, 'Precision']}
                      labelFormatter={(lbl) => `Recall: ${lbl}%`}
                    />
                    <Area
                      type="monotone"
                      dataKey="precision"
                      stroke="var(--yg-teal)"
                      strokeWidth={2}
                      fillOpacity={1}
                      fill="url(#prGrad)"
                    />
                  </AreaChart>
                )}
              </ResponsiveContainer>
            )}
          </div>
        </section>
      </div>

      {/* 3. Model Comparison Table */}
      {allModels && allModels.length > 0 && (
        <section className={styles.comparisonSection}>
          <div className={styles.cardTitle}>
            <span>Model Comparison</span>
            <span style={{ fontSize: 'var(--yg-text-xs)', color: 'var(--yg-text-muted)' }}>
              Click any row to inspect details above
            </span>
          </div>

          <div className={styles.tableWrap}>
            <table className={styles.table}>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Accuracy</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1-score</th>
                  <th>ROC-AUC</th>
                </tr>
              </thead>
              <tbody>
                {allModels.map((m) => {
                  const isSelected = model?.version === m.version;
                  const acc = getModelAccuracy(m);
                  const prec =
                    m.metrics?.precision != null
                      ? `${(m.metrics.precision * 100).toFixed(1)}%`
                      : 'N/A';
                  const rec =
                    m.metrics?.recall != null
                      ? `${(m.metrics.recall * 100).toFixed(1)}%`
                      : 'N/A';
                  const f1 = m.metrics?.f1 != null ? m.metrics.f1.toFixed(3) : 'N/A';
                  const rocAuc =
                    m.metrics?.rocAuc != null ? m.metrics.rocAuc.toFixed(3) : 'N/A';

                  return (
                    <tr
                      key={m.version}
                      className={`${styles.tableRowClickable} ${
                        isSelected ? styles.tableRowActive : ''
                      }`}
                      onClick={() => select(m.version)}
                    >
                      <td>
                        <div
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            gap: 'var(--yg-space-2)',
                            flexWrap: 'wrap',
                          }}
                        >
                          <span style={{ fontWeight: isSelected ? 600 : 400 }}>
                            {m.label}
                          </span>
                          {m.status === 'active' && <Badge tone="ok">Active</Badge>}
                          {m.selectedFinal && <Badge tone="info">Final Candidate</Badge>}
                          <ModelStatusBadge status={m.status} />
                          {isSelected && <Badge tone="ok">Inspecting</Badge>}
                        </div>
                      </td>
                      <td>{acc}</td>
                      <td>{prec}</td>
                      <td>{rec}</td>
                      <td>{f1}</td>
                      <td>{rocAuc}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
