import { useState } from 'react';
import { RotateCw, Trash2 } from 'lucide-react';
import { PageHeader } from '@/components/layout';
import { Button, ConfirmDialog, StatusIndicator } from '@/components/ui';
import { getRoute } from '@/config/routes';
import { useApiHealth } from '@/hooks/useApiHealth';
import { DEMO_ALLOWED, setDemoMode, useDemoMode } from '@/demo/demoMode';
import type { Status } from '@/types';
import styles from './SettingsPage.module.css';

const PREFIX = 'yieldguard:';

function clearLocalPreferences() {
  try {
    Object.keys(window.localStorage).filter((k) => k.startsWith(PREFIX)).forEach((k) => window.localStorage.removeItem(k));
  } catch {
    /* storage unavailable */
  }
}

export default function SettingsPage() {
  const route = getRoute('settings');
  const { state, recheck } = useApiHealth();
  const [confirming, setConfirming] = useState(false);
  const [cleared, setCleared] = useState(false);
  const demo = useDemoMode();

  const status: Status = state.kind === 'online' ? 'ok' : state.kind === 'offline' ? 'crit' : 'idle';
  const detail =
    state.kind === 'online' ? `${state.health.service} ${state.health.version}, database ${state.health.database}`
    : state.kind === 'offline' ? `${state.reason} Start the backend with the commands in the README.`
    : 'Checking the connection.';

  return (
    <>
      <PageHeader title={route.title} summary={route.summary} />
      <div className={styles.stack}>
        <section className={styles.section} aria-labelledby="conn">
          <div>
            <h2 id="conn" className={styles.h}>API connection</h2>
            <p className={styles.p}>{detail}</p>
          </div>
          <div className={styles.row}>
            <StatusIndicator status={status} label={state.kind === 'online' ? 'Online' : state.kind === 'offline' ? 'Offline' : 'Checking'} pulse={state.kind === 'checking'} />
            <Button icon={<RotateCw size={14} />} onClick={recheck}>Check connection</Button>
          </div>
        </section>
        {DEMO_ALLOWED ? (
        <section className={styles.section} aria-labelledby="demo">
          <div>
            <h2 id="demo" className={styles.h}>Simulated demo data</h2>
            <p className={styles.p}>For interface review only. When on, models, metrics, predictions, and history are generated locally and labelled as simulated on every page. Off by default. Turn it off before using the product with real data.</p>
          </div>
          <Button variant={demo ? 'primary' : 'secondary'} aria-pressed={demo} onClick={() => setDemoMode(!demo)}>{demo ? 'Demo data is on' : 'Turn on demo data'}</Button>
        </section>
        ) : null}
        <section className={styles.section} aria-labelledby="prefs">
          <div>
            <h2 id="prefs" className={styles.h}>Local preferences</h2>
            <p className={styles.p}>Interface preferences are stored in this browser only. Clearing them does not affect any prediction data.</p>
            {cleared ? <p className={styles.done} role="status">Local preferences cleared.</p> : null}
          </div>
          <Button variant="danger" icon={<Trash2 size={14} />} onClick={() => setConfirming(true)}>Clear preferences</Button>
        </section>
      </div>
      <ConfirmDialog
        open={confirming}
        destructive
        title="Clear local preferences?"
        description="This resets saved interface preferences in this browser. Prediction history is not affected."
        confirmLabel="Clear preferences"
        onCancel={() => setConfirming(false)}
        onConfirm={() => { clearLocalPreferences(); setDemoMode(false); setConfirming(false); setCleared(true); }}
      />
    </>
  );
}
