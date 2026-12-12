import { useSyncExternalStore } from 'react';

/**
 * Demo mode is OFF by default and is opt-in from Settings. When on, the API layer serves SIMULATED fixtures from
 * ./demoData.ts so the interface can be reviewed without a backend. Nothing produced in demo mode is model output.
 */
const KEY = 'yieldguard:demo-mode';
/** Demo fixtures exist only in builds made with VITE_ENABLE_DEMO=true. Production builds can never serve them. */
export const DEMO_ALLOWED = import.meta.env.VITE_ENABLE_DEMO === 'true';
const listeners = new Set<() => void>();

export function isDemoMode(): boolean {
  if (!DEMO_ALLOWED) return false;
  try {
    return window.localStorage.getItem(KEY) === '1';
  } catch {
    return false;
  }
}

export function setDemoMode(on: boolean): void {
  if (!DEMO_ALLOWED) return;
  try {
    if (on) window.localStorage.setItem(KEY, '1');
    else window.localStorage.removeItem(KEY);
  } catch {
    /* storage unavailable: demo mode cannot be enabled */
  }
  listeners.forEach((l) => l());
}

const subscribe = (cb: () => void) => {
  listeners.add(cb);
  return () => { listeners.delete(cb); };
};

export const useDemoMode = () => useSyncExternalStore(subscribe, isDemoMode, () => false);
