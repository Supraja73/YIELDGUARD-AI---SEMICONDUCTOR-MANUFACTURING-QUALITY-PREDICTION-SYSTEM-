import type { ReactNode } from 'react';

/** Shared domain types. Mirrors PROJECT_CONTRACT.md §6 (API) and §7 (schemas). */

export type Status = 'ok' | 'info' | 'warn' | 'crit' | 'idle';

export interface HealthResponse {
  status: 'ok';
  service: string;
  version: string;
  database: 'connected' | 'unconfigured' | 'unreachable';
}

export type ApiState =
  | { kind: 'checking' }
  | { kind: 'online'; health: HealthResponse }
  | { kind: 'offline'; reason: string };

export interface TableColumn<T> {
  key: string;
  header: string;
  /** Render monospaced (IDs, timestamps, measurements). */
  mono?: boolean;
  align?: 'left' | 'right';
  render: (row: T) => ReactNode;
}

export interface FilterOption {
  value: string;
  label: string;
}
