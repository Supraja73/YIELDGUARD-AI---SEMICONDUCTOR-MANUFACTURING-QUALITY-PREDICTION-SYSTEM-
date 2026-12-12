import styles from './ScoreBar.module.css';

interface Props {
  score: number;
  threshold: number;
}

/** Score against the decision threshold. The scale ends just past the larger of the two so both stay visible. */
export function ScoreBar({ score, threshold }: Props) {
  const max = Math.min(1, Math.max(score, threshold) * 1.6) || 1;
  const pct = (v: number) => `${Math.min(100, (v / max) * 100)}%`;
  const above = score >= threshold;
  return (
    <div className={styles.root}>
      <div className={styles.track} role="img" aria-label={`Score ${score.toFixed(3)}, decision threshold ${threshold.toFixed(3)}, ${above ? 'at or above' : 'below'} the threshold`}>
        <div className={`${styles.fill} ${above ? styles.over : ''}`} style={{ width: pct(score) }} />
        <div className={styles.tick} style={{ left: pct(threshold) }} />
      </div>
      <div className={styles.scale} aria-hidden="true"><span>0</span><span>threshold {threshold.toFixed(3)}</span><span>{max.toFixed(2)}</span></div>
    </div>
  );
}
