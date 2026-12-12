import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError, apiGet, apiPost, apiPostForm, isUnavailable } from './client';
import { expectEvaluation, expectPage, expectPrediction } from './guards';

const reply = (status: number, body: unknown, raw = false) =>
  vi.fn().mockResolvedValue({ ok: status >= 200 && status < 300, status, json: raw ? () => Promise.reject(new Error('not json')) : () => Promise.resolve(body) });

afterEach(() => vi.unstubAllGlobals());

describe('api client error handling', () => {
  it('returns parsed JSON on success and sends JSON bodies with a content type', async () => {
    const f = reply(201, { id: 'x' });
    vi.stubGlobal('fetch', f);
    expect(await apiPost('/predictions', { a: 1 })).toEqual({ id: 'x' });
    const init = f.mock.calls[0]![1] as RequestInit;
    expect(init.method).toBe('POST');
    expect((init.headers as Record<string, string>)['Content-Type']).toBe('application/json');
  });

  it('does not force a content type on multipart uploads', async () => {
    const f = reply(200, {});
    vi.stubGlobal('fetch', f);
    await apiPostForm('/datasets/validate', new FormData());
    expect((f.mock.calls[0]![1] as RequestInit).headers).not.toHaveProperty('Content-Type');
  });

  it('surfaces a FastAPI string detail as the message', async () => {
    vi.stubGlobal('fetch', reply(422, { detail: '3 required feature(s) are missing.' }));
    await expect(apiPost('/predictions', {})).rejects.toMatchObject({ message: '3 required feature(s) are missing.', status: 422 });
  });

  it('surfaces the first message of an array detail', async () => {
    vi.stubGlobal('fetch', reply(422, { detail: [{ msg: 'field required', loc: ['body'] }] }));
    await expect(apiGet('/x')).rejects.toMatchObject({ message: 'field required' });
  });

  it('falls back to the status when the error body has no detail', async () => {
    vi.stubGlobal('fetch', reply(500, { oops: true }));
    await expect(apiGet('/x')).rejects.toMatchObject({ message: 'The API returned 500.', status: 500 });
  });

  it('treats network failure as unavailable', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')));
    const err = await apiGet('/x').catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(isUnavailable(err)).toBe(true);
  });

  it('treats a non-JSON success (SPA fallback, wrong address) as unavailable, not as a server error', async () => {
    vi.stubGlobal('fetch', reply(200, null, true));
    const err = await apiGet('/models').catch((e: unknown) => e);
    expect(isUnavailable(err)).toBe(true);
    expect((err as ApiError).status).toBe(502);
  });

  it('treats a non-JSON gateway failure as unavailable', async () => {
    vi.stubGlobal('fetch', reply(500, null, true));
    expect(isUnavailable(await apiGet('/x').catch((e: unknown) => e))).toBe(true);
  });

  it('classifies statuses: 404/501/502/503 are unavailable; 4xx validation and JSON 500 are not', () => {
    for (const s of [404, 501, 502, 503]) expect(isUnavailable(new ApiError('x', s))).toBe(true);
    for (const s of [400, 413, 422, 500]) expect(isUnavailable(new ApiError('x', s))).toBe(false);
    expect(isUnavailable(new Error('plain'))).toBe(false);
  });

  it('rethrows aborts untouched', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new DOMException('aborted', 'AbortError')));
    await expect(apiGet('/x')).rejects.toMatchObject({ name: 'AbortError' });
  });
});

describe('response guards reject malformed payloads', () => {
  const pred = { id: 'a', createdAt: '2024-01-01T00:00:00Z', modelVersion: 'm', predictedClass: 'fail', probability: 0.2, threshold: 0.1 };
  it('accepts a well-formed prediction and page', () => {
    expect(() => expectPrediction(pred)).not.toThrow();
    expect(() => expectPage({ items: [pred], total: 1 })).not.toThrow();
  });
  it.each([
    [{ ...pred, predictedClass: 'maybe' }], [{ ...pred, probability: 'x' }], [{ ...pred, threshold: undefined }], [null], ['string'],
  ])('rejects bad prediction %#', (bad) => expect(() => expectPrediction(bad)).toThrow(/unexpected shape/));
  it('rejects malformed pages and evaluations', () => {
    expect(() => expectPage({ items: [{}], total: 1 })).toThrow();
    expect(() => expectPage({ items: 'x', total: 1 })).toThrow();
    expect(() => expectEvaluation({ modelVersion: 'm' })).toThrow();
  });
});
