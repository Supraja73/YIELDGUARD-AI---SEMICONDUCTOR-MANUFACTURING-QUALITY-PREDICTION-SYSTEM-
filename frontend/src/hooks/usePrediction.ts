import { useCallback, useRef, useState } from 'react';
import { submitPrediction } from '@/api/ml';
import { isUnavailable } from '@/api/client';
import type { PredictionRecord, PredictionRequest } from '@/types/ml';

export type PredictionState =
  | { status: 'idle' }
  | { status: 'pending' }
  | { status: 'success'; record: PredictionRecord }
  | { status: 'error'; message: string; unavailable: boolean };

/** Submits one prediction. A ref guards against double submission even before React re-renders. */
export function usePrediction() {
  const [state, setState] = useState<PredictionState>({ status: 'idle' });
  const inFlight = useRef(false);

  const run = useCallback(async (req: PredictionRequest) => {
    if (inFlight.current) return;
    inFlight.current = true;
    setState({ status: 'pending' });
    try {
      const record = await submitPrediction(req);
      setState({ status: 'success', record });
    } catch (err) {
      const unavailable = isUnavailable(err);
      setState({ status: 'error', unavailable, message: unavailable ? 'The prediction service is not available right now.' : err instanceof Error ? err.message : 'The request failed.' });
    } finally {
      inFlight.current = false;
    }
  }, []);

  const reset = useCallback(() => setState({ status: 'idle' }), []);
  return { state, run, reset };
}
