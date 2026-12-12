import type { ReactNode } from 'react';
import styles from './StateBlock.module.css';

interface Props {
  title: string;
  description: string;
  icon?: ReactNode;
  action?: ReactNode;
}

export function EmptyState({ title, description, icon, action }: Props) {
  return (
    <div className={styles.root}>
      {icon ? <div className={styles.icon} aria-hidden="true">{icon}</div> : null}
      <h3 className={styles.title}>{title}</h3>
      <p className={styles.text}>{description}</p>
      {action ? <div className={styles.action}>{action}</div> : null}
    </div>
  );
}
