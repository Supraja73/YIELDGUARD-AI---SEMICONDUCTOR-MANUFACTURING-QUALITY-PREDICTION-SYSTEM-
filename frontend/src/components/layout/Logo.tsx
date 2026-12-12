/** YieldGuard mark: a wafer outline cut by die-grid lines with one highlighted die. */
export function Logo({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden="true">
      <circle cx="16" cy="16" r="12.5" stroke="var(--yg-teal)" strokeWidth="1.5" />
      <path d="M3.5 16h25M16 3.5v25M8 8.5l16 15M24 8.5l-16 15" stroke="var(--yg-teal)" strokeWidth="0.8" opacity="0.4" />
      <rect x="13" y="13" width="6" height="6" fill="var(--yg-teal)" />
    </svg>
  );
}
