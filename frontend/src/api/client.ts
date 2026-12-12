/** Thin fetch wrapper. All backend access goes through here (PROJECT_CONTRACT.md §6). */
const BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '/api').replace(/\/$/, '');

export class ApiError extends Error {
  readonly status: number | null;
  constructor(message: string, status: number | null = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

/** FastAPI returns { detail: string } or { detail: [{ msg, loc }] }. Turn either into one readable sentence. */
function detailFrom(body: unknown): string | null {
  if (typeof body !== 'object' || body === null || !('detail' in body)) return null;
  const detail = (body as { detail: unknown }).detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    const first: unknown = detail[0];
    if (typeof first === 'object' && first !== null && 'msg' in first) return String((first as { msg: unknown }).msg);
  }
  return null;
}

async function request<T>(path: string, init: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE_URL}${path}`, { ...init, headers: { Accept: 'application/json', ...init.headers } });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') throw err;
    throw new ApiError('The API could not be reached.');
  }
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    // A success or gateway failure with no JSON means nothing API-shaped answered here (wrong address, SPA fallback,
    // proxy with no backend). Report that as "unavailable" (502), not as a server error.
    if (response.ok || response.status >= 500) throw new ApiError('The API did not return JSON. It may not be running at this address.', 502);
  }
  if (!response.ok) throw new ApiError(detailFrom(body) ?? `The API returned ${response.status}.`, response.status);
  return body as T;
}

export const apiGet = <T>(path: string, signal?: AbortSignal) => request<T>(path, { signal });

export const apiPostForm = <T>(path: string, form: FormData, signal?: AbortSignal) => request<T>(path, { method: 'POST', signal, body: form });

export const apiPost = <T>(path: string, payload: unknown, signal?: AbortSignal) =>
  request<T>(path, { method: 'POST', signal, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });

/** True when the failure means "this capability is not there", as opposed to the server rejecting a valid call. */
export function isUnavailable(err: unknown): boolean {
  return err instanceof ApiError && (err.status === null || err.status === 404 || err.status === 501 || err.status === 502 || err.status === 503);
}
