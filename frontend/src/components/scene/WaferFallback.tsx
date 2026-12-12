import styles from './WaferViewport.module.css';

/** Static SVG stand-in shown only when WebGL is unavailable. Not a substitute for the 3D scene. */
export function WaferFallback() {
  return (
    <div className={styles.fallback}>
      <svg viewBox="0 0 240 240" role="img" aria-label="Flat diagram of a wafer with a die grid" className={styles.fallbackSvg}>
        <defs>
          <pattern id="yg-dies" width="14" height="17" patternUnits="userSpaceOnUse">
            <rect x="1" y="1" width="12" height="15" fill="none" stroke="var(--yg-teal)" strokeOpacity="0.35" />
          </pattern>
          <clipPath id="yg-wafer"><circle cx="120" cy="120" r="104" /></clipPath>
        </defs>
        <circle cx="120" cy="120" r="112" fill="var(--yg-raised)" stroke="var(--yg-line-strong)" />
        <rect x="16" y="16" width="208" height="208" fill="url(#yg-dies)" clipPath="url(#yg-wafer)" />
        <path d="M112 232a8 8 0 0 1 16 0" fill="var(--yg-bg)" />
      </svg>
      <p className={styles.fallbackText}>The interactive 3D wafer needs WebGL, which this browser does not provide. Everything else on the page works normally.</p>
    </div>
  );
}
