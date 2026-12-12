import type { TooltipProps } from 'recharts';

/** Shared Recharts styling so every chart uses the same tokens. */
export const CHART = {
  teal: 'var(--yg-teal)', blue: 'var(--yg-blue)', warn: 'var(--yg-warn)', crit: 'var(--yg-crit)',
  grid: 'var(--yg-line)', axis: 'var(--yg-text-faint)', muted: 'var(--yg-text-muted)',
} as const;

export const AXIS_PROPS = { stroke: CHART.axis, tick: { fill: CHART.muted, fontSize: 11 }, tickLine: false } as const;

/** Dark tooltip matching the design system. `format` turns each entry into display text. */
export function ChartTooltip({ active, payload, label, format, labelFormat }: TooltipProps<number, string> & { format?: (v: number, name: string) => string; labelFormat?: (l: string | number) => string }) {
  if (!active || !payload || payload.length === 0) return null;
  return (
    <div style={{ background: 'var(--yg-overlay)', border: 'var(--yg-border-strong)', borderRadius: 4, padding: '6px 10px', boxShadow: 'var(--yg-shadow-overlay)', fontFamily: 'var(--yg-font-mono)', fontSize: 11 }}>
      {label !== undefined ? <div style={{ color: 'var(--yg-text-muted)', marginBottom: 2 }}>{labelFormat ? labelFormat(label) : label}</div> : null}
      {payload.map((p) => (
        <div key={String(p.dataKey)} style={{ color: 'var(--yg-text)' }}>
          <span style={{ color: p.color }}>{p.name}</span>: {typeof p.value === 'number' ? (format ? format(p.value, String(p.name)) : p.value.toFixed(3)) : '—'}
        </div>
      ))}
    </div>
  );
}
