import { Badge, Callout } from '@/components/ui';
import type { Evaluation } from '@/types/ml';
import { formatPercent } from '@/utils/format';
import wf from './Workflow.module.css';
import styles from './EvaluationDetails.module.css';

const f3 = (v: number | null | undefined) => (v === null || v === undefined ? 'Not evaluated' : v.toFixed(3));
const LABELS: Array<[string, string]> = [['prAuc', 'PR-AUC'], ['precision', 'Failure precision'], ['recall', 'Failure recall'], ['f1', 'F1-score'], ['rocAuc', 'ROC-AUC'], ['balancedAccuracy', 'Balanced accuracy'], ['accuracy', 'Accuracy']];

/** Everything the report records beyond the headline metrics: uncertainty, class counts, threshold policy, calibration. */
export function EvaluationDetails({ ev }: { ev: Evaluation }) {
  const ci = ev.confidenceIntervals95;
  const value = (k: string): number | null | undefined => (k === 'accuracy' ? ev.accuracy : (ev.metrics as unknown as Record<string, number | null>)[k]);
  const cal = ev.calibration;
  const policy = ev.thresholdPolicy;
  return (
    <div className={wf.stack}>
      {ev.classCounts ? (
        <p className={wf.muted}>
          Training: <span className="mono">{ev.classCounts.train.fail}</span> failures and <span className="mono">{ev.classCounts.train.pass.toLocaleString()}</span> passes. Hold-out test: <span className="mono">{ev.classCounts.test.fail}</span> failures and <span className="mono">{ev.classCounts.test.pass.toLocaleString()}</span> passes.
          {ev.noSkillPrAuc !== undefined ? <> A model with no skill would score a PR-AUC of about <span className="mono">{ev.noSkillPrAuc.toFixed(3)}</span>.</> : null}
        </p>
      ) : null}
      {ci ? (
        <>
          <Callout tone="warn" title="These estimates are uncertain">
            <p>The hold-out set contains only {ev.failureCount} failures, so every figure below could move a lot with different data. Intervals are 95% bootstrap ranges over the hold-out set. They do not include the uncertainty from choosing the model and threshold.</p>
          </Callout>
          <div className={styles.wrap} tabIndex={0} role="region" aria-label="Metrics with confidence intervals, scrollable">
            <table className={styles.table}>
              <caption className="visually-hidden">Hold-out metrics with 95% bootstrap intervals</caption>
              <thead><tr><th scope="col">Metric</th><th scope="col">Estimate</th><th scope="col">95% interval</th></tr></thead>
              <tbody>
                {LABELS.map(([k, label]) => (
                  <tr key={k}><th scope="row">{label}</th><td className="mono">{f3(value(k))}</td><td className="mono">{ci[k] ? `${ci[k]![0].toFixed(3)} to ${ci[k]![1].toFixed(3)}` : 'Not available'}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : null}
      {ev.crossValidation ? (
        <p className={wf.muted}>Cross-validation on the training portion ({ev.crossValidation.folds} folds): average precision <span className="mono">{ev.crossValidation.apMean.toFixed(3)} ± {ev.crossValidation.apStd.toFixed(3)}</span>, ROC-AUC <span className="mono">{ev.crossValidation.aucMean.toFixed(3)} ± {ev.crossValidation.aucStd.toFixed(3)}</span> (mean ± standard deviation across folds).</p>
      ) : null}
      {policy ? (
        <Callout title="How the decision threshold was chosen">
          <p>Policy <span className="mono">{policy.policy}</span>, selected on {policy.selectedOn}, never on the hold-out set. It assumes a missed failure costs {policy.costFalseNegative}× a needless inspection ({policy.costFalsePositive}). {policy.assumption} On training folds this threshold flagged {formatPercent(policy.oofFlaggedFraction)} of samples, catching {policy.oofRecall === null ? 'n/a' : formatPercent(policy.oofRecall)} of failures at {policy.oofPrecision === null ? 'n/a' : formatPercent(policy.oofPrecision)} precision.</p>
        </Callout>
      ) : null}
      {cal ? (
        <section aria-labelledby="cal-h" className={wf.stack}>
          <h3 id="cal-h" className={wf.h3}>Probability calibration</h3>
          <div className={wf.row}>
            <Badge tone={cal.decision?.scoresDeclaredCalibrated ? 'ok' : 'warn'}>{cal.decision ? (cal.decision.scoresDeclaredCalibrated ? 'Scores declared calibrated' : 'Scores not declared calibrated') : 'Not assessed for this model'}</Badge>
            {cal.decision ? <Badge>{cal.decision.usedSigmoidCalibration ? 'Sigmoid calibration applied' : 'Raw scores'}</Badge> : null}
          </div>
          <dl className={wf.kv}>
            {cal.outOfFold ? <><dt>Training folds: ECE / Brier skill</dt><dd>{cal.outOfFold.ece.toFixed(3)} / {cal.outOfFold.brierSkill === null ? 'n/a' : cal.outOfFold.brierSkill.toFixed(3)}</dd></> : null}
            <dt>Hold-out: ECE / Brier skill</dt><dd>{cal.holdOut.ece.toFixed(3)} / {cal.holdOut.brierSkill === null ? 'n/a' : cal.holdOut.brierSkill.toFixed(3)}</dd>
          </dl>
          {cal.decision ? <p className={wf.faint}>{cal.decision.rule}. With few failures, calibration cannot be verified precisely, so treat a score as a risk indicator, not a promise.</p> : null}
        </section>
      ) : null}
    </div>
  );
}
