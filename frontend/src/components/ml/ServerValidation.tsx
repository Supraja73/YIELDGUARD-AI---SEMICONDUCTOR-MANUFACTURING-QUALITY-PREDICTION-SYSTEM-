import { useEffect, useRef, useState } from 'react';
import { ShieldCheck } from 'lucide-react';
import { validateDataset } from '@/api/ml';
import { isUnavailable } from '@/api/client';
import { Badge, Button, Callout } from '@/components/ui';
import { useDataset } from '@/features/dataset/DatasetContext';
import type { DatasetValidation, ModelVersion } from '@/types/ml';
import wf from './Workflow.module.css';

type State = { status: 'idle' } | { status: 'pending' } | { status: 'done'; result: DatasetValidation } | { status: 'error'; message: string; unavailable: boolean };

/** Optional, user-initiated check. This is the one place the whole file is sent to the API (analysed in memory, not stored). */
export function ServerValidation({ model }: { model: ModelVersion }) {
  const { file } = useDataset();
  const [state, setState] = useState<State>({ status: 'idle' });
  const inFlight = useRef(false);

  useEffect(() => setState({ status: 'idle' }), [file, model.version]);
  if (!file) return null;

  const run = async () => {
    if (inFlight.current) return;
    inFlight.current = true;
    setState({ status: 'pending' });
    try {
      setState({ status: 'done', result: await validateDataset(file, model.version) });
    } catch (err) {
      const unavailable = isUnavailable(err);
      setState({ status: 'error', unavailable, message: unavailable ? 'The validation service is not available right now.' : err instanceof Error ? err.message : 'Validation failed.' });
    } finally {
      inFlight.current = false;
    }
  };

  return (
    <div className={wf.stack}>
      <div className={wf.row}>
        <Button icon={<ShieldCheck size={14} />} onClick={run} disabled={state.status === 'pending'} aria-busy={state.status === 'pending'}>
          {state.status === 'pending' ? 'Checking with the server…' : 'Check this file with the server'}
        </Button>
        <span className={wf.faint}>Sends the whole file for validation against {model.version}. It is analysed in memory and not stored; only summary metadata is kept.</span>
      </div>
      {state.status === 'error' ? <Callout tone="crit" title={state.unavailable ? 'Validation service unavailable' : 'Validation failed'} alert>{state.message}</Callout> : null}
      {state.status === 'done' ? (
        <Callout tone={state.result.valid ? 'info' : 'warn'} title={state.result.valid ? 'The server accepts this file for this model' : 'The server found problems with this file'}>
          <p>
            <Badge tone={state.result.valid ? 'ok' : 'warn'}>{state.result.valid ? 'Compatible' : 'Not compatible'}</Badge>{' '}
            {state.result.matchedFeatures ?? 0} of {model.features.length} model features matched by name
            {state.result.eligibleRows !== null ? `; ${state.result.eligibleRows.toLocaleString()} of ${state.result.rows.toLocaleString()} rows eligible` : ''}.
          </p>
          {state.result.issues.map((i) => (<p key={i.code + i.message}><strong>{i.level === 'error' ? 'Error' : 'Note'}:</strong> {i.message}</p>))}
          {state.result.missingFeatureCount > 0 ? <p className="mono">Missing: {state.result.missingFeatures.join(', ')}{state.result.missingFeatureCount > state.result.missingFeatures.length ? ', …' : ''}</p> : null}
        </Callout>
      ) : null}
    </div>
  );
}
