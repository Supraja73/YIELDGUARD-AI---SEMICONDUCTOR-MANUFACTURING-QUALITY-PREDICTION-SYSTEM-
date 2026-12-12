import type { ReactNode } from 'react';
import styles from './AccessibleChart.module.css';

export interface ChartTable {
  caption: string;
  headers: string[];
  rows: Array<Array<string | number>>;
}

interface Props {
  /** One or two sentences describing what the chart shows, for people who cannot see it. */
  summary: string;
  height?: number;
  legend?: Array<{ label: string; swatch: 'teal' | 'blue' | 'warn' | 'muted' | 'crit' }>;
  /** Optional text alternative. Rendered in a collapsed <details>. */
  table?: ChartTable;
  children: ReactNode;
}

/** Wraps a chart so it has a text description, a legend, and an optional data table fallback. */
export function AccessibleChart({ summary, height = 260, legend, table, children }: Props) {
  return (
    <div className={styles.root}>
      {legend ? (
        <ul className={styles.legend} aria-label="Chart legend">
          {legend.map((l) => (<li key={l.label}><span className={`${styles.swatch} ${styles[l.swatch]}`} aria-hidden="true" />{l.label}</li>))}
        </ul>
      ) : null}
      <div role="img" aria-label={summary} className={styles.plot} style={{ height }}>{children}</div>
      {table ? (
        <details className={styles.details}>
          <summary>View data as table</summary>
          <div className={styles.scroll}>
            <table className={styles.table}>
              <caption className="visually-hidden">{table.caption}</caption>
              <thead><tr>{table.headers.map((h) => (<th key={h} scope="col">{h}</th>))}</tr></thead>
              <tbody>{table.rows.map((r, i) => (<tr key={i}>{r.map((c, j) => (<td key={j} className="mono">{c}</td>))}</tr>))}</tbody>
            </table>
          </div>
        </details>
      ) : null}
    </div>
  );
}
