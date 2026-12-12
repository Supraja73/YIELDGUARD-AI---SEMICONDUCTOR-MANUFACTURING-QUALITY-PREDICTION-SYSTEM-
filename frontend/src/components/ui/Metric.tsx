import type { Status } from '@/types';
import { cn } from '@/utils/cn';
import styles from './Metric.module.css';

interface Props {
  label: string;
  /** Pre-formatted value. Pass null when no measurement exists; it renders as an em dash. */
  value: string | null;
  unit?: string;
  hint?: string;
  status?: Status;
  /** Text shown when value is null. Defaults to an em dash. */
  emptyLabel?: string;
  /** Larger numeral for the figures a page leads with. */
  prominent?: boolean;
}

export function Metric({ label, value, unit, hint, status, emptyLabel, prominent }: Props) {
  return (
    <div className={cn(styles.root, status && styles[status])}>
      <dt className={styles.label}>{label}</dt>
      <dd className={styles.value}>
        <span className={cn(value === null ? styles.emptyText : 'mono', styles.number, value === null && styles.empty, prominent && value !== null && styles.prominent)}>{value ?? emptyLabel ?? '—'}</span>
        {unit && value !== null ? <span className={styles.unit}>{unit}</span> : null}
      </dd>
      {hint ? <dd className={styles.hint}>{hint}</dd> : null}
    </div>
  );
}
