import type { ReactNode } from 'react';
import { ButtonLink } from '@/components/ui';
import { cn } from '@/utils/cn';
import styles from './CapabilitySection.module.css';

interface Props {
  id: string;
  title: string;
  body: string;
  points: string[];
  to: string;
  linkLabel: string;
  visual: ReactNode;
  /** Short statement of what the visual is, so illustrations are never mistaken for data. */
  visualNote: string;
  flip?: boolean;
}

export function CapabilitySection({ id, title, body, points, to, linkLabel, visual, visualNote, flip }: Props) {
  return (
    <section className={cn(styles.root, flip && styles.flip)} aria-labelledby={id}>
      <div className={styles.text}>
        <h2 id={id} className={styles.title}>{title}</h2>
        <p className={styles.body}>{body}</p>
        <ul className={styles.points}>
          {points.map((p) => (<li key={p}>{p}</li>))}
        </ul>
        <ButtonLink to={to} variant="ghost">{linkLabel}</ButtonLink>
      </div>
      <figure className={styles.visual}>
        <div className={styles.canvas}>{visual}</div>
        <figcaption className={styles.note}>{visualNote}</figcaption>
      </figure>
    </section>
  );
}
