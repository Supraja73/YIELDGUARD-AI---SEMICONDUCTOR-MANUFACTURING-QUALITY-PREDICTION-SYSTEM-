import type { ReactNode } from 'react';
import type { Status } from '@/types';
import { cn } from '@/utils/cn';
import styles from './Badge.module.css';

interface Props {
  tone?: Status;
  variant?: Status;
  children: ReactNode;
  /** Render in monospace (identifiers, versions). */
  mono?: boolean;
}

/** Compact label. Always carries text, so colour is never the only signal. */
export function Badge({ tone, variant, children, mono }: Props) {
  const effectiveTone = tone || variant || 'idle';
  return <span className={cn(styles.root, styles[effectiveTone], mono && 'mono')}>{children}</span>;
}
