import type { ReactNode } from 'react';
import { EmptyState } from './EmptyState';
import { ErrorState } from './ErrorState';
import { Skeleton } from './Skeleton';
import styles from './ChartPanel.module.css';

interface Props {
  title: string;
  description?: string;
  /** Toolbar controls rendered at the right of the header. */
  actions?: ReactNode;
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
  /** Provide when there is no data so the panel shows an honest empty state. */
  empty?: { title: string; description: string } | null;
  children?: ReactNode;
  /** Drop the minimum body height for short, text-like content. */
  compact?: boolean;
}

export function ChartPanel({ title, description, actions, loading, error, onRetry, empty, children, compact }: Props) {
  let body: ReactNode = children;
  if (loading) body = <div className={styles.loading}><Skeleton height="14rem" label={`Loading ${title}`} /></div>;
  else if (error) body = <ErrorState description={error} onRetry={onRetry} />;
  else if (empty) body = <EmptyState title={empty.title} description={empty.description} />;

  return (
    <section className={styles.root} aria-label={title}>
      <header className={styles.header}>
        <div>
          <h2 className={styles.title}>{title}</h2>
          {description ? <p className={styles.description}>{description}</p> : null}
        </div>
        {actions ? <div className={styles.actions}>{actions}</div> : null}
      </header>
      <div className={compact ? `${styles.body} ${styles.compact}` : styles.body}>{body}</div>
    </section>
  );
}
