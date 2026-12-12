import type { ReactNode } from 'react';
import type { TableColumn } from '@/types';
import { cn } from '@/utils/cn';
import { EmptyState } from './EmptyState';
import { ErrorState } from './ErrorState';
import { Skeleton } from './Skeleton';
import styles from './DataTable.module.css';

interface Props<T> {
  caption: string;
  columns: TableColumn<T>[];
  rows: T[];
  rowKey: (row: T) => string;
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
  empty: { title: string; description: string; action?: ReactNode };
}

export function DataTable<T>({ caption, columns, rows, rowKey, loading, error, onRetry, empty }: Props<T>) {
  if (error) return <ErrorState description={error} onRetry={onRetry} />;

  return (
    <div className={styles.wrap}>
      <div className={styles.scroll} tabIndex={0} role="region" aria-label={`${caption}, scrollable`}>
        <table className={styles.table}>
          <caption className="visually-hidden">{caption}</caption>
          <thead>
            <tr>
              {columns.map((c) => (
                <th key={c.key} scope="col" className={cn(c.align === 'right' && styles.right)}>{c.header}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {loading
              ? Array.from({ length: 4 }, (_, i) => (
                  <tr key={i}>
                    {columns.map((c) => (
                      <td key={c.key}><Skeleton height="0.9rem" label="Loading row" /></td>
                    ))}
                  </tr>
                ))
              : rows.map((row) => (
                  <tr key={rowKey(row)}>
                    {columns.map((c) => (
                      <td key={c.key} className={cn(c.mono && 'mono', c.align === 'right' && styles.right)}>{c.render(row)}</td>
                    ))}
                  </tr>
                ))}
          </tbody>
        </table>
      </div>
      {!loading && rows.length === 0 ? (
        <EmptyState title={empty.title} description={empty.description} action={empty.action} />
      ) : null}
    </div>
  );
}
