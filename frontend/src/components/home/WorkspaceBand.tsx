import { Link } from 'react-router-dom';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip as RTooltip, XAxis, YAxis } from 'recharts';
import { getOverview } from '@/api/ml';
import { MetricsSummary } from '@/components/ml/MetricsSummary';
import { AccessibleChart, Badge, ButtonLink, Callout, ChartPanel, Metric, StatusIndicator } from '@/components/ui';
import { AXIS_PROPS, CHART, ChartTooltip } from '@/components/ui/chartTheme';
import { ROUTES } from '@/config/routes';
import { useDemoMode } from '@/demo/demoMode';
import { useDataset } from '@/features/dataset/DatasetContext';
import { RISK_POLICY, riskCategory, riskLabel } from '@/features/risk/riskPolicy';
import { useApiHealth } from '@/hooks/useApiHealth';
import { useApiResource } from '@/hooks/useApiResource';
import { useModels, useSelectedModel } from '@/hooks/useModels';
import type { Status } from '@/types';
import { formatPercent, formatTimestamp } from '@/utils/format';
import styles from './WorkspaceBand.module.css';

const RISK_FILL: Record<string, string> = { low: CHART.teal, elevated: CHART.blue, high: CHART.warn, critical: CHART.crit };
const NA = 'Not available';

/** Operations overview. Every value comes from the API (or the labelled demo fixtures) or from the file you uploaded. */
export function WorkspaceBand() {
  const demo = useDemoMode();
  const { state: health } = useApiHealth();
  const { state: ov } = useApiResource(getOverview, [demo]);
  const { state: models } = useModels();
  const { model } = useSelectedModel(models.status === 'ready' ? models.data : null);
  const { dataset: ds, stats } = useDataset();
  const tiles = ROUTES.filter((r) => r.id !== 'overview');

  const data = ov.status === 'ready' ? ov.data : null;
  const loading = ov.status === 'loading';
  const status: Status = health.kind === 'online' ? 'ok' : health.kind === 'offline' ? 'crit' : 'idle';
  const apiLabel = health.kind === 'online' ? 'API online' : health.kind === 'offline' ? 'API offline' : 'Checking API';
  const unavailableMsg = ov.status === 'unavailable' ? ov.reason : ov.status === 'error' ? ov.message : null;
  const risk = data?.riskDistribution ? RISK_POLICY.map((p) => ({ category: p.category, label: p.label, count: data.riskDistribution![p.category] })) : null;
  const localConst = stats ? [...stats.values()].filter((s) => s.constant).length : null;

  return (
    <section id="workspace" className={styles.root} aria-labelledby="workspace-title">
      <div className={styles.divider} aria-hidden="true"><span>Operations overview</span></div>
      <header className={styles.header}>
        <div>
          <h2 id="workspace-title" className={styles.title}>Workspace</h2>
          <p className={styles.lead}>What the system has processed, how the selected model performs, and the latest predictions. Values appear only when the API reports them or when you upload a file.</p>
        </div>
        <StatusIndicator status={status} label={apiLabel} pulse={health.kind === 'checking'} />
      </header>

      {unavailableMsg ? (
        <Callout tone="warn" title={ov.status === 'unavailable' ? 'Overview data is not available' : 'Overview data could not be loaded'}>
          <p>{unavailableMsg} {ov.status === 'unavailable' ? 'Expected: GET /api/overview. Values below read "Not available" rather than showing placeholders.' : ''}</p>
        </Callout>
      ) : null}

      <dl className={styles.metrics}>
        <Metric label="Samples processed" value={data?.processedSamples?.toLocaleString() ?? null} emptyLabel={loading ? 'Loading…' : NA} hint="Samples scored by the API" />
        <Metric label="Predicted failures" value={data?.predictedFailures?.toLocaleString() ?? null} emptyLabel={loading ? 'Loading…' : NA} hint="Model predictions, not confirmed failures" status="warn" />
        <Metric label="Selected model" value={model?.version ?? data?.selectedModelVersion ?? null} emptyLabel={loading ? 'Loading…' : NA} hint={model ? `${model.status[0]!.toUpperCase()}${model.status.slice(1)} · ${model.label}` : undefined} />
        <Metric label="Last evaluation (UTC)" value={data?.lastEvaluationAt ? formatTimestamp(data.lastEvaluationAt) : null} emptyLabel={loading ? 'Loading…' : 'Not evaluated'} />
      </dl>
      <p className={styles.note}>Predictions and verified outcomes are different things. The failure count above is how many samples the model classified as failures; it says nothing about how many failures occurred in manufacturing.</p>

      <div className={styles.grid}>
        <ChartPanel
          title="Dataset quality"
          description="Backend dataset, and the file you uploaded in this browser"
          loading={loading && !ds}
          empty={!data?.datasetQuality && !ds ? { title: 'No dataset information', description: 'Upload a CSV on the Predict page, or connect the API to report the evaluation dataset.' } : null}
        >
          <div className={styles.stackSm}>
            {data?.datasetQuality ? (
              <dl className={styles.kv}>
                <dt>Dataset</dt><dd>{data.datasetQuality.datasetId}</dd>
                <dt>Rows × columns</dt><dd>{data.datasetQuality.rows.toLocaleString()} × {data.datasetQuality.columns.toLocaleString()}</dd>
                <dt>Missing values</dt><dd>{formatPercent(data.datasetQuality.missingFraction)}</dd>
                <dt>Constant sensors</dt><dd>{data.datasetQuality.constantSensors ?? 'Not available'}</dd>
              </dl>
            ) : null}
            {ds ? (
              <div className={styles.local}>
                <p className={styles.localTitle}><Badge tone="info">Uploaded file</Badge> <span className="mono">{ds.fileName}</span></p>
                <dl className={styles.kv}>
                  <dt>Rows × columns</dt><dd>{ds.rowCount.toLocaleString()} × {ds.columns.length.toLocaleString()}</dd>
                  <dt>Missing values</dt><dd>{formatPercent(ds.sensorCells ? ds.missingCells / ds.sensorCells : 0)}</dd>
                  <dt>Constant sensors</dt><dd>{localConst}</dd>
                  <dt>Labels</dt><dd>{ds.target ? `${ds.target.failCount.toLocaleString()} fail, ${ds.target.passCount.toLocaleString()} pass` : 'None'}</dd>
                </dl>
              </div>
            ) : null}
          </div>
        </ChartPanel>

        <ChartPanel
          title="Failure-risk distribution"
          description="Saved predictions by risk category (policy in Predict)"
          loading={loading}
          empty={!risk ? { title: 'No risk data', description: 'The distribution appears once the API reports saved predictions.' } : risk.every((r) => r.count === 0) ? { title: 'No predictions yet', description: 'Nothing has been scored.' } : null}
        >
          {risk ? (
            <AccessibleChart
              height={200}
              summary={`Bar chart of saved predictions by risk category: ${risk.map((r) => `${r.label} ${r.count}`).join(', ')}.`}
              table={{ caption: 'Predictions by risk category', headers: ['Category', 'Predictions'], rows: risk.map((r) => [r.label, r.count]) }}
            >
              <ResponsiveContainer>
                <BarChart data={risk} margin={{ left: 0, right: 8, top: 8, bottom: 4 }}>
                  <CartesianGrid stroke={CHART.grid} strokeDasharray="2 4" vertical={false} />
                  <XAxis dataKey="label" {...AXIS_PROPS} />
                  <YAxis allowDecimals={false} {...AXIS_PROPS} width={32} />
                  <RTooltip cursor={{ fill: 'rgb(255 255 255 / 0.04)' }} content={<ChartTooltip format={(v) => String(v)} />} />
                  <Bar dataKey="count" name="Predictions" isAnimationActive={false}>{risk.map((r) => (<Cell key={r.category} fill={RISK_FILL[r.category]} />))}</Bar>
                </BarChart>
              </ResponsiveContainer>
            </AccessibleChart>
          ) : null}
        </ChartPanel>

        <ChartPanel
          title="Recent prediction activity"
          description="Latest saved predictions"
          loading={loading}
          actions={<ButtonLink to="/history" variant="ghost">All history</ButtonLink>}
          empty={!data || data.recentPredictions.length === 0 ? { title: 'No recent predictions', description: 'Saved predictions will be listed here.' } : null}
        >
          {data ? (
            <ul className={styles.recent}>
              {data.recentPredictions.map((p) => (
                <li key={p.id}>
                  <Link to={`/history?id=${encodeURIComponent(p.id)}`} className={styles.recentItem}>
                    <span className="mono">{p.id}</span>
                    <Badge tone={p.predictedClass === 'fail' ? 'warn' : 'ok'}>{p.predictedClass === 'fail' ? 'Predicted failure' : 'Predicted pass'}</Badge>
                    <span className="mono">{p.probability === null ? '—' : p.probability.toFixed(3)}</span>
                    <span className={styles.faint}>{riskLabel(riskCategory(p.probability, p.threshold))} · {formatTimestamp(p.createdAt)}</span>
                  </Link>
                </li>
              ))}
            </ul>
          ) : null}
        </ChartPanel>

        <ChartPanel
          title="Model evaluation summary"
          description={data?.evaluation ? `${data.evaluation.modelVersion} on ${data.evaluation.datasetId}` : 'Failure-class metrics'}
          loading={loading}
          actions={<ButtonLink to="/analytics" variant="ghost">Open analytics</ButtonLink>}
          empty={!data?.evaluation ? { title: 'Not evaluated', description: 'No evaluation results are available. Metrics are shown only when computed from labelled data.' } : null}
        >
          {data?.evaluation ? <MetricsSummary metrics={data.evaluation.metrics} compact /> : null}
        </ChartPanel>
      </div>

      <nav aria-label="Workspace sections">
        <ul className={styles.tiles}>
          {tiles.map(({ id, path, label, summary, icon: Icon }) => (
            <li key={id}>
              <Link to={path} className={styles.tile}>
                <Icon size={18} aria-hidden="true" className={styles.tileIcon} />
                <span className={styles.tileLabel}>{label}</span>
                <span className={styles.tileText}>{summary}</span>
              </Link>
            </li>
          ))}
        </ul>
      </nav>
    </section>
  );
}
