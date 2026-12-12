import { useCallback, useMemo } from 'react';
import { listExperimentalModels, listModels } from '@/api/ml';
import { useDemoMode } from '@/demo/demoMode';
import type { ModelVersion } from '@/types/ml';
import { useApiResource } from './useApiResource';
import { useLocalStorage } from './useLocalStorage';

/** Production model registry. Re-fetches when demo mode is toggled. */
export function useModels() {
  const demo = useDemoMode();
  return useApiResource(listModels, [demo]);
}

/** Verified experimental model catalogue (kept separate from production registry). */
export function useExperimentalModels() {
  const demo = useDemoMode();
  return useApiResource(listExperimentalModels, [demo]);
}

/** Combined selectable list of production + verified experimental models while exposing separate arrays. */
export function useAllModels() {
  const prod = useModels();
  const exp = useExperimentalModels();
  const production = useMemo<ModelVersion[]>(
    () => (prod.state.status === 'ready' ? prod.state.data : []),
    [prod.state],
  );
  const experimental = useMemo<ModelVersion[]>(
    () => (exp.state.status === 'ready' ? exp.state.data : []),
    [exp.state],
  );
  const data = useMemo<ModelVersion[] | null>(() => {
    if (prod.state.status !== 'ready' && exp.state.status !== 'ready') return null;
    return [...production, ...experimental];
  }, [prod.state.status, exp.state.status, production, experimental]);
  const reload = useCallback(() => {
    prod.reload();
    exp.reload();
  }, [prod, exp]);
  const loading = prod.state.status === 'loading' || exp.state.status === 'loading';
  const error =
    prod.state.status === 'error'
      ? prod.state.message
      : prod.state.status === 'unavailable'
      ? prod.state.reason
      : null;
  return {
    data,
    production,
    experimental,
    loading,
    error,
    reload,
  };
}

/**
 * Selected model version, remembered per browser. The default prefers the model the backend marks active,
 * then a validated one, then the first listed. A default is a convenience and says nothing about approval.
 */
export function useSelectedModel(models: ModelVersion[] | null) {
  const [stored, setStored] = useLocalStorage<string | null>('yieldguard:model-version', null);
  const model = useMemo(() => {
    if (!models || models.length === 0) return null;
    return models.find((m) => m.version === stored) ?? models.find((m) => m.status === 'active') ?? models.find((m) => m.status === 'validated') ?? models[0] ?? null;
  }, [models, stored]);
  const select = useCallback((version: string) => setStored(version), [setStored]);
  return { model, select };
}
