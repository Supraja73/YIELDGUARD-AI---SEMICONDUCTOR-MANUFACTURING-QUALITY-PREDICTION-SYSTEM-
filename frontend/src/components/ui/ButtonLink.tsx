import type { ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { cn } from '@/utils/cn';
import styles from './Button.module.css';

interface Props {
  to: string;
  variant?: 'primary' | 'secondary' | 'ghost';
  icon?: ReactNode;
  children: ReactNode;
  className?: string;
}

/** A router link styled as a Button. Use for navigation; use Button for actions. */
export function ButtonLink({ to, variant = 'secondary', icon, children, className }: Props) {
  return (
    <Link to={to} className={cn(styles.root, styles[variant], styles.link, className)}>
      {icon}
      {children}
    </Link>
  );
}
