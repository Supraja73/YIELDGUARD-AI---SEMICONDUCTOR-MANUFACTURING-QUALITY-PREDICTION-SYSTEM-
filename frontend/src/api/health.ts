import { apiGet } from './client';
import type { HealthResponse } from '@/types';

export const fetchHealth = (signal?: AbortSignal) => apiGet<HealthResponse>('/health', signal);
