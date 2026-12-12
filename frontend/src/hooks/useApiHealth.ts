import { useCallback, useEffect, useState } from 'react';
import { fetchHealth } from '@/api/health';
import type { ApiState } from '@/types';

/** Reports real backend reachability. Never fabricates an "online" state. */
export function useApiHealth() {
  const [state, setState] = useState<ApiState>({ kind: 'checking' });
  const [tick, setTick] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setState({ kind: 'checking' });
    fetchHealth(controller.signal)
      .then((health) => setState({ kind: 'online', health }))
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setState({ kind: 'offline', reason: err instanceof Error ? err.message : 'Unknown error.' });
      });
    return () => controller.abort();
  }, [tick]);

  const recheck = useCallback(() => setTick((n) => n + 1), []);
  return { state, recheck };
}
