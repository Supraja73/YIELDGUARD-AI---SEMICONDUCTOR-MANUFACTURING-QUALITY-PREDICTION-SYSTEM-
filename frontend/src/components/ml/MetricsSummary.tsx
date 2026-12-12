import { Metric } from '@/components/ui';
import type { Metrics } from '@/types/ml';
import wf from './Workflow.module.css';
import styles from './MetricsSummary.module.css';

const f3 = (v: number | null | undefined) => (v === null || v === undefined ? null : v.toFixed(3));

/**
 * Evaluation metrics. The failure-class figures that matter for imbalanced data lead; accuracy-style figures follow.
 * A metric that was not computed from labelled data reads "Not evaluated".
 */
export function MetricsSummary({ metrics, compact }: { metrics: Metrics | null; compact?: boolean }) {
  const m = metrics;
  return (
    <div className={wf.stack}>
      <dl className={styles.lead}>
        <Metric label="PR-AUC" value={f3(m?.prAuc)} emptyLabel="Not evaluated" status="ok" prominent={!compact} hint="Area under the precision-recall curve" />
        <Metric label="Failure precision" value={f3(m?.precision)} emptyLabel="Not evaluated" status="ok" prominent={!compact} hint="Of predicted failures, share that were failures" />
        <Metric label="Failure recall" value={f3(m?.recall)} emptyLabel="Not evaluated" status="ok" prominent={!compact} hint="Of actual failures, share that were found" />
      </dl>
      <dl className={styles.rest}>
        <Metric label="F1-score" value={f3(m?.f1)} emptyLabel="Not evaluated" />
        <Metric label="ROC-AUC" value={f3(m?.rocAuc)} emptyLabel="Not evaluated" />
        <Metric label="Balanced accuracy" value={f3(m?.balancedAccuracy)} emptyLabel="Not evaluated" />
      </dl>
    </div>
  );
}
