import { Bar, BarChart, Cell, ReferenceLine, ResponsiveContainer, Tooltip as RTooltip, XAxis, YAxis } from 'recharts';
import { AccessibleChart, Badge, Callout, Metric } from '@/components/ui';
import { AXIS_PROPS, CHART, ChartTooltip } from '@/components/ui/chartTheme';
import { RISK_POLICY, riskCategory, riskLabel } from '@/features/risk/riskPolicy';
import type { ModelVersion, PredictionRecord } from '@/types/ml';
import type { Status } from '@/types';
import { formatTimestamp } from '@/utils/format';
import { ScoreBar } from './ScoreBar';
import wf from './Workflow.module.css';

const TONE: Record<string, Status> = { low: 'ok', elevated: 'info', high: 'warn', critical: 'crit' };

interface Props {
  record: PredictionRecord;
  /** The model that produced it, when known. Used to explain whether explanations are supported. */
  model?: ModelVersion | null;
  /** Compact mode drops the interpretation block (used in the history detail view). */
  compact?: boolean;
}

export function PredictionResult({ record, model, compact }: Props) {
  const { probability: score, threshold, predictedClass: cls } = record;
  const category = riskCategory(score, threshold);
  const calibrated = record.probabilityCalibrated === true;
  const scoreLabel = calibrated ? 'Failure probability' : 'Model score (failure class)';
  const contrib = record.contributions ? [...record.contributions].sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)).slice(0, 8) : null;

  return (
    <div className={wf.stack}>
      <div className={wf.rowBetween}>
        <div>
          <p className={wf.faint}>Predicted class</p>
          <p style={{ fontSize: 'var(--yg-text-xl)', fontWeight: 600, letterSpacing: '-0.02em' }}>{cls === 'fail' ? 'Predicted failure' : 'Predicted pass'}</p>
        </div>
        <div className={wf.row}>
          <Badge tone={TONE[category ?? ''] ?? 'idle'}>Risk: {riskLabel(category)}</Badge>
          {record.simulated ? <Badge tone="warn">Simulated</Badge> : null}
        </div>
      </div>

      {score !== null ? <ScoreBar score={score} threshold={threshold} /> : <Callout tone="warn" title="No score returned">The model did not return a score, so risk category and threshold comparison are unavailable.</Callout>}

      <dl className={wf.metrics}>
        <Metric label={scoreLabel} value={score === null ? null : score.toFixed(3)} hint={calibrated ? 'Calibrated' : record.probabilityCalibrated === false ? 'Not calibrated' : 'Calibration unknown'} />
        <Metric label="Decision threshold" value={threshold.toFixed(3)} />
        <Metric label="Model version" value={record.modelVersion} />
        <Metric label="Predicted at (UTC)" value={formatTimestamp(record.createdAt)} />
      </dl>

      {compact ? null : (
        <Callout title="How to read this result">
          <p>
            {score === null ? 'No score was returned. ' : `The sample scored ${score.toFixed(3)} against a threshold of ${threshold.toFixed(3)}, so the model classifies it as a predicted ${cls === 'fail' ? 'failure' : 'pass'}. `}
            {calibrated
              ? 'This model reports a calibrated probability, so the score can be read as an estimated chance of failure.'
              : 'This score is not known to be a calibrated probability. Read it as a ranking score relative to the threshold, not as a literal percentage chance of failure.'}
          </p>
          <p>A probability is not the same as confidence. The score says how strongly this sample resembles failures the model saw; it does not say how reliable the model is. For that, see the evaluation metrics on the Analytics page. This is a model output for one sample, not a confirmed manufacturing outcome.</p>
        </Callout>
      )}

      {contrib && contrib.length > 0 ? (
        <section aria-labelledby={`contrib-${record.id}`} className={wf.stack}>
          <h3 id={`contrib-${record.id}`} className={wf.h3}>Leading contributing features</h3>
          <AccessibleChart
            height={Math.max(160, contrib.length * 30 + 40)}
            summary={`Bar chart of the ${contrib.length} features with the largest effect on this prediction. ${contrib.map((c) => `${c.feature} ${c.contribution >= 0 ? 'raises' : 'lowers'} the score by ${Math.abs(c.contribution).toFixed(3)}`).join('; ')}.`}
            legend={[{ label: 'Pushes toward failure', swatch: 'crit' }, { label: 'Pushes toward pass', swatch: 'blue' }]}
            table={{ caption: 'Feature contributions', headers: ['Feature', 'Value', 'Contribution'], rows: contrib.map((c) => [c.feature, c.value === null ? 'missing' : Number(c.value.toPrecision(5)), c.contribution.toFixed(4)]) }}
          >
            <ResponsiveContainer>
              <BarChart data={contrib} layout="vertical" margin={{ left: 8, right: 16, top: 4, bottom: 4 }}>
                <XAxis type="number" {...AXIS_PROPS} />
                <YAxis type="category" dataKey="feature" width={92} {...AXIS_PROPS} />
                <ReferenceLine x={0} stroke={CHART.axis} />
                <RTooltip cursor={{ fill: 'rgb(255 255 255 / 0.04)' }} content={<ChartTooltip format={(v) => v.toFixed(4)} />} />
                <Bar dataKey="contribution" name="Contribution" isAnimationActive={false}>
                  {contrib.map((c) => (<Cell key={c.feature} fill={c.contribution >= 0 ? CHART.crit : CHART.blue} />))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </AccessibleChart>
          <p className={wf.faint}>Contributions describe how the model arrived at this score for this sample. They show model behaviour, not causes in the process, and feature names carry no physical meaning unless the dataset documentation gives one.</p>
        </section>
      ) : model && !model.explanationSupported ? (
        <Callout title="No explanation for this model">This model version does not provide feature contributions.</Callout>
      ) : (
        <Callout title="No explanation returned">The API returned no feature contributions for this prediction.</Callout>
      )}

      {compact ? null : (
        <details className={wf.faint}>
          <summary style={{ cursor: 'pointer' }}>Risk category policy</summary>
          <ul className={wf.list} style={{ marginTop: 'var(--yg-space-2)' }}>
            {RISK_POLICY.map((r) => (<li key={r.category}><strong>{r.label}</strong>: {r.rule}</li>))}
          </ul>
          <p style={{ marginTop: 'var(--yg-space-2)' }}>Categories compare the score with this model's own threshold. They describe distance from the decision line, not true failure likelihood.</p>
        </details>
      )}
    </div>
  );
}
