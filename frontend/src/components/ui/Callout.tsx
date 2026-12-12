import type { ReactNode } from 'react';
import { AlertTriangle, FlaskConical, Info } from 'lucide-react';
import { cn } from '@/utils/cn';
import styles from './Callout.module.css';

interface Props {
  tone?: 'info' | 'warn' | 'crit' | 'demo';
  variant?: 'info' | 'warn' | 'crit' | 'error' | 'demo';
  title?: string;
  children: ReactNode;
  /** Use role="alert" for problems the person must notice. */
  alert?: boolean;
}

export function Callout({ tone, variant, title, children, alert }: Props) {
  const effectiveTone: 'info' | 'warn' | 'crit' | 'demo' =
    tone || (variant === 'error' ? 'crit' : variant) || 'info';
  const Icon = effectiveTone === 'info' ? Info : effectiveTone === 'demo' ? FlaskConical : AlertTriangle;
  return (
    <div className={cn(styles.root, styles[effectiveTone])} role={alert ? 'alert' : 'note'}>
      <Icon size={16} className={styles.icon} aria-hidden="true" />
      <div>
        {title ? <p className={styles.title}>{title}</p> : null}
        <div className={styles.body}>{children}</div>
      </div>
    </div>
  );
}
