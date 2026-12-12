import { useRef } from 'react';
import { Atmosphere } from '@/components/visual/Atmosphere';
import { WaferViewport } from '@/components/scene/WaferViewport';
import { ButtonLink, StatusIndicator } from '@/components/ui';
import { useParallaxVars } from '@/hooks/useParallaxVars';
import styles from './Hero.module.css';

export function Hero() {
  const ref = useRef<HTMLElement>(null);
  useParallaxVars(ref);

  return (
    <section ref={ref} className={styles.root} aria-labelledby="hero-title">
      <Atmosphere />
      <div className={styles.stage}>
        <WaferViewport />
        <p className={`${styles.marker} ${styles.markerTop}`} aria-hidden="true">
          <span className={styles.cross} />
          <span>Ø 300 mm, reference model</span>
        </p>
        <p className={`${styles.marker} ${styles.markerMid}`} aria-hidden="true">
          <span className={styles.ping} />
          <span>Die grid, reference layout</span>
        </p>
      </div>

      <div className={styles.copy}>
        <p className={styles.label}>
          <span className={styles.rule} aria-hidden="true" />
          Manufacturing intelligence platform
        </p>
        <h1 id="hero-title" className={styles.title}>Precision intelligence for semiconductor manufacturing.</h1>
        <p className={styles.lead}>
          Detect failure risk, investigate sensor behavior, and understand model decisions across complex manufacturing processes.
        </p>
        <div className={styles.actions}>
          <ButtonLink to="/predict" variant="primary">Analyze manufacturing data</ButtonLink>
          <ButtonLink to="/analytics">Explore model performance</ButtonLink>
        </div>
        <p className={styles.status}>
          <StatusIndicator status="idle" label="No equipment connected" />
        </p>
      </div>
    </section>
  );
}
