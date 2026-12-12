import { cloneElement, useId, useState, type ReactElement } from 'react';
import styles from './Tooltip.module.css';

interface Props {
  content: string;
  children: ReactElement<{ 'aria-describedby'?: string }>;
  side?: 'top' | 'bottom' | 'bottom-end' | 'right';
  /** Stretch the wrapper to the full width of its container (for list items). */
  block?: boolean;
}

/** Hover and keyboard-focus tooltip. The trigger keeps its own semantics; the tip is referenced via aria-describedby. */
export function Tooltip({ content, children, side = 'top', block }: Props) {
  const id = useId();
  const [open, setOpen] = useState(false);
  return (
    <span
      className={block ? `${styles.root} ${styles.block}` : styles.root}
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
      onFocus={() => setOpen(true)}
      onBlur={() => setOpen(false)}
      onKeyDown={(e) => e.key === 'Escape' && setOpen(false)}
    >
      {cloneElement(children, { 'aria-describedby': id })}
      <span id={id} role="tooltip" className={`${styles.tip} ${styles[side === 'bottom-end' ? 'bottomEnd' : side]}`} data-open={open}>{content}</span>
    </span>
  );
}
