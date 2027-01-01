import { createClientError, mapApiError, parseErrorEnvelope } from './api-errors';

function apiError(status: number, code: string, message: string) {
  return {
    status,
    body: { error: { code, message, details: { field: 'weights' } } },
  };
}

describe('API error mapping', () => {
  it('parses the typed backend error envelope', () => {
    const parsed = parseErrorEnvelope({
      error: { code: 'WORK_LIMIT', message: 'Too many paths', details: { limit: 2e10 } },
    });
    expect(parsed).toEqual({
      code: 'WORK_LIMIT',
      message: 'Too many paths',
      details: { limit: 2e10 },
    });
  });

  it.each<[string, number, RegExp]>([
    ['VALIDATION', 422, /validation|fix/i],
    ['DATA_UNAVAILABLE', 502, /market data/i],
    ['WORK_LIMIT', 422, /work limit/i],
    ['GPU_BUSY', 429, /gpu/i],
    ['OUT_OF_MEMORY', 503, /memory/i],
    ['LLM_UNAVAILABLE', 503, /provider/i],
  ])('maps %s to human-readable retry guidance', (code, status, guidancePattern) => {
    const mapped = mapApiError(apiError(status, code, `Server said ${code}`));

    expect(mapped.code).toBe(code);
    expect(mapped.retryable).toBe(true);
    expect(mapped.title.length).toBeGreaterThan(0);
    expect(mapped.message.length).toBeGreaterThan(0);
    const combined = `${mapped.title} ${mapped.message} ${mapped.retryGuidance}`;
    expect(combined).toMatch(guidancePattern);
    expect(mapped.detail).toBe(`Server said ${code}`);
  });

  it('maps a fetch network failure to NETWORK with retry guidance', () => {
    const mapped = mapApiError(new TypeError('Failed to fetch'));
    expect(mapped.code).toBe('NETWORK');
    expect(mapped.message).toMatch(/could not reach/i);
    expect(mapped.retryGuidance).toMatch(/check that the api is running/i);
  });

  it('maps FastAPI validation detail arrays to VALIDATION', () => {
    const mapped = mapApiError({
      status: 422,
      body: { detail: [{ msg: 'weights must sum to 1' }] },
    });
    expect(mapped.code).toBe('VALIDATION');
    expect(mapped.detail).toBe('weights must sum to 1');
  });

  it('preserves client validation messages', () => {
    const mapped = mapApiError(createClientError('VALIDATION', 'Weights must total 100%'));
    expect(mapped.code).toBe('VALIDATION');
    expect(mapped.detail).toBe('Weights must total 100%');
  });

  it('falls back to UNKNOWN for unrecognised errors', () => {
    const mapped = mapApiError(new Error('something unexpected'));
    expect(mapped.code).toBe('UNKNOWN');
    expect(mapped.detail).toBe('something unexpected');
  });
});
