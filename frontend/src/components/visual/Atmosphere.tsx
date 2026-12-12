import { useReducedMotion } from '@/hooks/useMediaQuery';
import styles from './Atmosphere.module.css';

/**
 * Background layers for the hero: low-contrast light, thin sensor-style traces, registration marks.
 * Everything is static CSS/SVG except two small markers that pulse (disabled for reduced motion).
 * Parallax is driven by --px / --py set on the parent; layers only translate a few pixels.
 */
export function Atmosphere() {
  const reduced = useReducedMotion();
  return (
    <div className={styles.root} aria-hidden="true">
      <div className={styles.light} />
      <svg className={styles.traces} viewBox="0 0 800 400" preserveAspectRatio="none">
        <path d="M0 300 H180 L210 270 H420 L450 300 H800" />
        <path d="M0 340 H120 L150 310 H340 L370 340 H800" />
        <path d="M300 0 V70 L330 100 V190 L360 220 H800" />
        {!reduced ? (
          <>
            <circle r="3" className={styles.runner}><animateMotion dur="14s" repeatCount="indefinite" path="M0 300 H180 L210 270 H420 L450 300 H800" /></circle>
            <circle r="3" className={styles.runner}><animateMotion dur="19s" repeatCount="indefinite" path="M300 0 V70 L330 100 V190 L360 220 H800" /></circle>
          </>
        ) : null}
      </svg>
      <span className={`${styles.reg} ${styles.tl}`} />
      <span className={`${styles.reg} ${styles.tr}`} />
      <span className={`${styles.reg} ${styles.bl}`} />
      <span className={`${styles.reg} ${styles.br}`} />
    </div>
  );
}
