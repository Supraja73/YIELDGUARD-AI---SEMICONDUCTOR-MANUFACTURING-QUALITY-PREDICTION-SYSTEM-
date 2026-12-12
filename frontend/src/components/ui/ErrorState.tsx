import { AlertTriangle, RotateCw } from 'lucide-react';
import { Button } from './Button';
import styles from './StateBlock.module.css';

interface Props {
  title?: string;
  /** What went wrong and what the person can do about it. */
  description: string;
  onRetry?: () => void;
}

export function ErrorState({ title = 'Something went wrong', description, onRetry }: Props) {
  return (
    <div className={styles.root} role="alert">
      <div className={`${styles.icon} ${styles.crit}`} aria-hidden="true"><AlertTriangle size={20} /></div>
      <h3 className={styles.title}>{title}</h3>
      <p className={styles.text}>{description}</p>
      {onRetry ? (
        <div className={styles.action}>
          <Button icon={<RotateCw size={14} />} onClick={onRetry}>Try again</Button>
        </div>
      ) : null}
    </div>
  );
}
