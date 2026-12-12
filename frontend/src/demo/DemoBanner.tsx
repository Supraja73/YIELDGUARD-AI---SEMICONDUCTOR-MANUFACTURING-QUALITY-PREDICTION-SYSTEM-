import { Button, Callout } from '@/components/ui';
import { setDemoMode, useDemoMode } from './demoMode';

/** Always visible while simulated data is on, on every page. */
export function DemoBanner() {
  const on = useDemoMode();
  if (!on) return null;
  return (
    <div style={{ marginBottom: 'var(--yg-space-5)' }}>
      <Callout tone="demo" title="Simulated demo data is on">
        <p>Models, metrics, predictions, and history on these pages are generated locally for interface review. No model was trained and no manufacturing record exists behind them. Your uploaded CSV is still read for real.</p>
        <p style={{ marginTop: 'var(--yg-space-2)' }}><Button variant="secondary" onClick={() => setDemoMode(false)}>Turn off demo data</Button></p>
      </Callout>
    </div>
  );
}
