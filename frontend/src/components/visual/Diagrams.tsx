import styles from './Diagrams.module.css';

/** Small illustrative SVGs for the homepage. All are labelled as illustrations and contain no measured values. */

export function WaferZonesDiagram() {
  const cells: JSX.Element[] = [];
  for (let i = -5; i <= 5; i++) {
    for (let j = -5; j <= 5; j++) {
      const x = 120 + i * 15;
      const y = 120 + j * 18;
      if (Math.hypot(i * 15 + 7, j * 18 + 9) < 88) cells.push(<rect key={`${i}:${j}`} x={x - 6.5} y={y - 8} width="13" height="16" className={styles.cell} />);
    }
  }
  return (
    <svg viewBox="0 0 240 240" className={styles.svg} role="img" aria-label="Illustration: a wafer divided into centre, middle and edge zones">
      <circle cx="120" cy="120" r="104" className={styles.outline} />
      {cells}
      <circle cx="120" cy="120" r="36" className={styles.zone} />
      <circle cx="120" cy="120" r="68" className={styles.zone} />
      <circle cx="120" cy="120" r="98" className={styles.zone} />
      <text x="120" y="124" className={styles.label} textAnchor="middle">center</text>
      <text x="120" y="56" className={styles.label} textAnchor="middle">middle</text>
      <text x="120" y="29" className={styles.label} textAnchor="middle">edge</text>
    </svg>
  );
}

function trace(seed: number): string {
  const pts: string[] = [];
  for (let x = 0; x <= 300; x += 6) {
    const y = Math.sin(x / 23 + seed) * 7 + Math.sin(x / 9 + seed * 2) * 2.5;
    pts.push(`${x},${y.toFixed(1)}`);
  }
  return pts.join(' ');
}

export function SensorTracesDiagram() {
  return (
    <svg viewBox="0 0 340 220" className={styles.svg} role="img" aria-label="Illustration: four sensor channels with one highlighted time window">
      <rect x="170" y="8" width="70" height="204" className={styles.window} />
      {[0, 1, 2, 3].map((n) => (
        <g key={n} transform={`translate(30 ${34 + n * 50})`}>
          <line x1="0" x2="300" y1="0" y2="0" className={styles.baseline} />
          <polyline points={trace(n * 1.7)} className={styles.trace} />
          <text x="-6" y="3" textAnchor="end" className={styles.label}>ch{n + 1}</text>
        </g>
      ))}
      <text x="205" y="218" textAnchor="middle" className={styles.label}>window under review</text>
    </svg>
  );
}

export function ContributionDiagram() {
  const rows = [0.62, 0.4, 0.28, 0.22, 0.14, 0.1];
  return (
    <svg viewBox="0 0 340 220" className={styles.svg} role="img" aria-label="Empty chart: feature contributions will appear after a prediction">
      <line x1="170" x2="170" y1="14" y2="196" className={styles.axis} />
      {rows.map((w, i) => {
        const y = 22 + i * 28;
        const left = i % 2 === 1;
        return (
          <g key={i}>
            <rect x={left ? 170 - w * 130 : 170} y={y} width={w * 130} height="14" className={styles.emptyBar} />
            <text x={left ? 176 : 164} y={y + 11} textAnchor={left ? 'start' : 'end'} className={styles.label}>feature {i + 1}</text>
          </g>
        );
      })}
      <text x="170" y="214" textAnchor="middle" className={styles.label}>pushes toward pass | pushes toward failure</text>
    </svg>
  );
}

export function RocDiagram() {
  return (
    <svg viewBox="0 0 340 220" className={styles.svg} role="img" aria-label="Empty ROC chart: no model has been evaluated yet">
      <rect x="60" y="14" width="200" height="176" className={styles.frame} />
      {[0.25, 0.5, 0.75].map((t) => (
        <g key={t}>
          <line x1={60 + t * 200} x2={60 + t * 200} y1="14" y2="190" className={styles.grid} />
          <line x1="60" x2="260" y1={190 - t * 176} y2={190 - t * 176} className={styles.grid} />
        </g>
      ))}
      <line x1="60" y1="190" x2="260" y2="14" className={styles.chance} />
      <text x="160" y="208" textAnchor="middle" className={styles.label}>false positive rate</text>
      <text x="22" y="102" textAnchor="middle" transform="rotate(-90 22 102)" className={styles.label}>true positive rate</text>
      <text x="160" y="106" textAnchor="middle" className={styles.note}>No evaluation yet</text>
      <text x="278" y="26" className={styles.label}>chance</text>
    </svg>
  );
}
