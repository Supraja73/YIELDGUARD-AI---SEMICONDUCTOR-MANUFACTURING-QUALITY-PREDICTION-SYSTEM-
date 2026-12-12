import { Search } from 'lucide-react';
import type { FilterOption } from '@/types';
import styles from './FilterControls.module.css';

export interface SelectFilter {
  id: string;
  label: string;
  value: string;
  options: FilterOption[];
  onChange: (value: string) => void;
}

export interface DateFilter {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
}

interface Props {
  dates?: DateFilter[];
  search?: { label: string; value: string; placeholder?: string; onChange: (value: string) => void };
  selects?: SelectFilter[];
  disabled?: boolean;
}

export function FilterControls({ search, selects = [], dates = [], disabled }: Props) {
  return (
    <div className={styles.root} role="group" aria-label="Filters">
      {search ? (
        <label className={styles.field}>
          <span className="visually-hidden">{search.label}</span>
          <Search size={14} className={styles.searchIcon} aria-hidden="true" />
          <input
            type="search"
            className={styles.input}
            value={search.value}
            placeholder={search.placeholder ?? search.label}
            disabled={disabled}
            onChange={(e) => search.onChange(e.target.value)}
          />
        </label>
      ) : null}
      {dates.map((d) => (
        <label key={d.id} className={styles.field}>
          <span className={styles.selectLabel}>{d.label}</span>
          <input type="date" className={styles.select} value={d.value} disabled={disabled} onChange={(e) => d.onChange(e.target.value)} />
        </label>
      ))}
      {selects.map((s) => (
        <label key={s.id} className={styles.field}>
          <span className={styles.selectLabel}>{s.label}</span>
          <select className={styles.select} value={s.value} disabled={disabled} onChange={(e) => s.onChange(e.target.value)}>
            {s.options.map((o) => (
              <option key={o.value} value={o.value}>{o.label}</option>
            ))}
          </select>
        </label>
      ))}
    </div>
  );
}
