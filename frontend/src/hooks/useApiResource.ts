import { useCallback, useEffect, useState } from 'react';
import { isUnavailable } from '@/api/client';

export type Resource<T> =
  | { status: 'loading' }
  | { status: 'ready'; data: T }
  /** The capability does not exist yet or the API cannot be reached. Not a user error. */
  | { status: 'unavailable'; reason: string }
  /** The API answered but the request failed. */
  | { status: 'error'; message: string };

/** Load a resource with explicit loading / ready / unavailable / error states. */
export function useApiResource<T>(load: (signal: AbortSignal) => Promise<T>, deps: readonly unknown[]) {
  const [state, setState] = useState<Resource<T>>({ status: 'loading' });
  const [tick, setTick] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setState({ status: 'loading' });
    load(controller.signal)
      .then((data) => !controller.signal.aborted && setState({ status: 'ready', data }))
      .catch((err: unknown) => {
        if (controller.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) return;
        const message = err instanceof Error ? err.message : 'Unknown error.';
        setState(isUnavailable(err) ? { status: 'unavailable', reason: message } : { status: 'error', message });
      });
    return () => controller.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick]);

  const reload = useCallback(() => setTick((n) => n + 1), []);
  return { state, reload };
}
