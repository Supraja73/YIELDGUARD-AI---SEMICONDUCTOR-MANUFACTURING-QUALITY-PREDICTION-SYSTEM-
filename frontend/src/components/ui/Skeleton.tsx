import styles from './Skeleton.module.css';

interface Props {
  width?: string;
  height?: string;
  /** Accessible description of what is loading. */
  label?: string;
}

export function Skeleton({ width = '100%', height = '1rem', label = 'Loading' }: Props) {
  return (
    <span className={styles.root} style={{ width, height }} role="status" aria-label={label}>
      <span className="visually-hidden">{label}</span>
    </span>
  );
}
