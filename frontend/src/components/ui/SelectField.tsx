import { useId, type ReactNode } from 'react';
import type { FilterOption } from '@/types';
import styles from './SelectField.module.css';

interface Props {
  label: string;
  value: string;
  options: FilterOption[];
  onChange: (value: string) => void;
  disabled?: boolean;
  hint?: ReactNode;
}

export function SelectField({ label, value, options, onChange, disabled, hint }: Props) {
  const id = useId();
  return (
    <div className={styles.root}>
      <label htmlFor={id} className={styles.label}>{label}</label>
      <select id={id} className={styles.select} value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)}>
        {options.map((o) => (<option key={o.value} value={o.value}>{o.label}</option>))}
      </select>
      {hint ? <p className={styles.hint}>{hint}</p> : null}
    </div>
  );
}
