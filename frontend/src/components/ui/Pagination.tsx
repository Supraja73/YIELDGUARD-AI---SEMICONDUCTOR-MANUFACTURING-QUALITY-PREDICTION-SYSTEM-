import { ChevronLeft, ChevronRight, ChevronsLeft, ChevronsRight } from 'lucide-react';
import styles from './Pagination.module.css';

interface Props {
  page: number;
  pageSize: number;
  total: number;
  onPageChange: (page: number) => void;
  noun?: string;
}

export function Pagination({ page, pageSize, total, onPageChange, noun = 'rows' }: Props) {
  const pages = Math.max(1, Math.ceil(total / pageSize));
  const from = total === 0 ? 0 : (page - 1) * pageSize + 1;
  const to = Math.min(total, page * pageSize);
  const btn = (label: string, target: number, disabled: boolean, icon: JSX.Element) => (
    <button type="button" className={styles.btn} aria-label={label} disabled={disabled} onClick={() => onPageChange(target)}>{icon}</button>
  );
  return (
    <nav className={styles.root} aria-label={`${noun} pagination`}>
      <p className={styles.range} aria-live="polite"><span className="mono">{from.toLocaleString()}–{to.toLocaleString()}</span> of <span className="mono">{total.toLocaleString()}</span> {noun}</p>
      <div className={styles.controls}>
        {btn('First page', 1, page <= 1, <ChevronsLeft size={14} />)}
        {btn('Previous page', page - 1, page <= 1, <ChevronLeft size={14} />)}
        <span className={styles.page}>Page <span className="mono">{page}</span> of <span className="mono">{pages}</span></span>
        {btn('Next page', page + 1, page >= pages, <ChevronRight size={14} />)}
        {btn('Last page', pages, page >= pages, <ChevronsRight size={14} />)}
      </div>
    </nav>
  );
}
