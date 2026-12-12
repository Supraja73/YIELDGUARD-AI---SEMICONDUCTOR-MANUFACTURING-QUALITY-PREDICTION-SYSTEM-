import { cn } from '@/utils/cn';
import styles from './ConfusionMatrix.module.css';

interface Props {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

/** Counts with row percentages. Failure-class cells are emphasised because the data is imbalanced. */
export function ConfusionMatrix({ tn, fp, fn, tp }: Props) {
  const pass = tn + fp;
  const fail = fn + tp;
  const pct = (n: number, d: number) => (d === 0 ? '—' : `${((n / d) * 100).toFixed(1)}%`);
  const cell = (label: string, n: number, d: number, cls: string | undefined, note: string) => (
    <td className={cn(styles.cell, cls)}>
      <span className={cn('mono', styles.count)}>{n.toLocaleString()}</span>
      <span className={styles.pct}>{pct(n, d)} of actual {note}</span>
      <span className="visually-hidden">{label}</span>
    </td>
  );
  return (
    <div className={styles.wrap}>
      <table className={styles.table}>
        <caption className="visually-hidden">Confusion matrix. Rows are actual classes, columns are predicted classes.</caption>
        <thead>
          <tr><td /><th scope="col" colSpan={2} className={styles.axis}>Predicted</th></tr>
          <tr><td /><th scope="col">Pass</th><th scope="col">Failure</th></tr>
        </thead>
        <tbody>
          <tr><th scope="row">Actual pass</th>{cell('True negatives', tn, pass, styles.neutral, 'pass')}{cell('False positives', fp, pass, styles.bad, 'pass')}</tr>
          <tr><th scope="row" className={styles.failRow}>Actual failure</th>{cell('False negatives, missed failures', fn, fail, styles.bad, 'failure')}{cell('True positives, caught failures', tp, fail, styles.good, 'failure')}</tr>
        </tbody>
      </table>
      <p className={styles.legend}>Missed failures (actual failure, predicted pass) are the costly cell for failure detection.</p>
    </div>
  );
}
