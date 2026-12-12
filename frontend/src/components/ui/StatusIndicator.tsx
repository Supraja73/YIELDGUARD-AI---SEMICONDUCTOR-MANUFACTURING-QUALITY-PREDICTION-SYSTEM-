import type { Status } from '@/types';
import { cn } from '@/utils/cn';
import styles from './StatusIndicator.module.css';

interface Props {
  status: Status;
  label: string;
  /** Pulse only for live/pending states; respects reduced motion via CSS. */
  pulse?: boolean;
}

export function StatusIndicator({ status, label, pulse = false }: Props) {
  return (
    <span className={styles.root}>
      <span className={cn(styles.dot, styles[status], pulse && styles.pulse)} aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}
