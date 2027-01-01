/** Typed API error envelope parsing and human-readable guidance. */

export const KNOWN_API_ERROR_CODES = [
  'VALIDATION',
  'DATA_UNAVAILABLE',
  'WORK_LIMIT',
  'GPU_BUSY',
  'OUT_OF_MEMORY',
  'LLM_UNAVAILABLE',
] as const;

export type KnownApiErrorCode = (typeof KNOWN_API_ERROR_CODES)[number];
export type ApiErrorCode = KnownApiErrorCode | 'NETWORK' | 'UNKNOWN';

export interface ApiErrorGuidance {
  code: ApiErrorCode;
  title: string;
  message: string;
  retryGuidance: string;
  detail?: string;
  status?: number;
  retryable: boolean;
}

interface ParsedEnvelope {
  code: string;
  message: string;
  details?: unknown;
}

interface ErrorLike {
  code?: unknown;
  status?: unknown;
  body?: unknown;
  message?: unknown;
}

const KNOWN_CODE_SET = new Set<string>(KNOWN_API_ERROR_CODES);

const GUIDANCE: Record<ApiErrorCode, Omit<ApiErrorGuidance, 'code' | 'detail' | 'status'>> = {
  VALIDATION: {
    title: 'Invalid request',
    message: 'Some inputs did not pass validation.',
    retryGuidance: 'Fix the highlighted values and try again.',
    retryable: true,
  },
  DATA_UNAVAILABLE: {
    title: 'Market data unavailable',
    message: 'The requested market data could not be loaded.',
    retryGuidance: 'Check the ticker symbols or try again later. Cached or synthetic data may still be available.',
    retryable: true,
  },
  WORK_LIMIT: {
    title: 'Simulation too large',
    message: 'This run exceeds the configured work limit.',
    retryGuidance: 'Reduce the number of paths, shorten the horizon, or use fewer assets, then retry.',
    retryable: true,
  },
  GPU_BUSY: {
    title: 'GPU busy',
    message: 'Another simulation is currently using the GPU.',
    retryGuidance: 'Wait a moment for the current run to finish, then retry.',
    retryable: true,
  },
  OUT_OF_MEMORY: {
    title: 'Out of memory',
    message: 'There is not enough memory available for this run.',
    retryGuidance: 'Reduce paths, choose float32 precision, or switch the device to CPU, then retry.',
    retryable: true,
  },
  LLM_UNAVAILABLE: {
    title: 'AI provider unavailable',
    message: 'The language model provider could not be reached.',
    retryGuidance: 'Manual simulations still work. Try again later or switch providers.',
    retryable: true,
  },
  NETWORK: {
    title: 'API unreachable',
    message: 'Could not reach the Tyche API server.',
    retryGuidance: 'Check that the API is running and reachable, then retry.',
    retryable: true,
  },
  UNKNOWN: {
    title: 'Request failed',
    message: 'The request did not complete successfully.',
    retryGuidance: 'Check the API connection and try again.',
    retryable: true,
  },
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function stringifyDetail(detail: unknown): string | undefined {
  if (typeof detail === 'string' && detail.trim() !== '') return detail;
  if (Array.isArray(detail)) {
    const messages = detail
      .map(item => {
        if (isRecord(item) && typeof item.msg === 'string') return item.msg;
        if (typeof item === 'string') return item;
        return null;
      })
      .filter((item): item is string => item !== null);
    if (messages.length > 0) return messages.join('; ');
  }
  return undefined;
}

/** Parse a backend error envelope: { error: { code, message, details } }. */
export function parseErrorEnvelope(body: unknown): ParsedEnvelope | null {
  if (!isRecord(body)) return null;

  const envelope = body.error;
  if (isRecord(envelope) && typeof envelope.code === 'string') {
    const message =
      typeof envelope.message === 'string' && envelope.message.trim() !== ''
        ? envelope.message
        : stringifyDetail(body.detail) ?? envelope.code;
    return {
      code: envelope.code,
      message,
      details: envelope.details,
    };
  }

  // FastAPI's native validation shape: { detail: [...] }.
  const detailMessage = stringifyDetail(body.detail);
  if (detailMessage) {
    return { code: 'VALIDATION', message: detailMessage, details: body.detail };
  }

  return null;
}

function resolveCode(rawCode: string | undefined, status: number | undefined): ApiErrorCode {
  if (rawCode && KNOWN_CODE_SET.has(rawCode)) return rawCode as KnownApiErrorCode;
  if (rawCode === 'NETWORK') return 'NETWORK';
  if (status === 422) return 'VALIDATION';
  if (status === 429) return 'GPU_BUSY';
  if (status === 503) return 'OUT_OF_MEMORY';
  if (status === 502) return 'DATA_UNAVAILABLE';
  return 'UNKNOWN';
}

function looksLikeNetworkError(error: ErrorLike): boolean {
  if (error.status !== undefined) return false;
  if (typeof error.message !== 'string') return false;
  const message = error.message.toLowerCase();
  return (
    message.includes('failed to fetch') ||
    message.includes('fetch failed') ||
    message.includes('networkerror') ||
    message.includes('network request failed') ||
    message.includes('econnrefused') ||
    message.includes('load failed')
  );
}

/** Convert any thrown value into a typed, human-readable API error description. */
export function mapApiError(error: unknown): ApiErrorGuidance {
  let code: ApiErrorCode = 'UNKNOWN';
  let detail: string | undefined;
  let status: number | undefined;

  if (isRecord(error)) {
    const errorLike = error as ErrorLike;
    if (typeof errorLike.status === 'number') status = errorLike.status;

    const envelope = parseErrorEnvelope(errorLike.body);
    if (envelope) {
      code = resolveCode(envelope.code, status);
      detail = envelope.message;
    } else if (typeof errorLike.code === 'string' && (KNOWN_CODE_SET.has(errorLike.code) || errorLike.code === 'NETWORK')) {
      code = errorLike.code as ApiErrorCode;
      if (typeof errorLike.message === 'string' && errorLike.message.trim() !== '') {
        detail = errorLike.message;
      }
    } else if (looksLikeNetworkError(errorLike)) {
      code = 'NETWORK';
    } else if (typeof errorLike.message === 'string' && errorLike.message.trim() !== '') {
      detail = errorLike.message;
      code = resolveCode(undefined, status);
    }
  } else if (typeof error === 'string' && error.trim() !== '') {
    detail = error;
  }

  const base = GUIDANCE[code];
  return {
    code,
    title: base.title,
    message: base.message,
    retryGuidance: base.retryGuidance,
    retryable: base.retryable,
    ...(detail ? { detail } : {}),
    ...(status !== undefined ? { status } : {}),
  };
}

/** Build a client-side error object compatible with mapApiError. */
export function createClientError(code: KnownApiErrorCode, message: string): {
  code: KnownApiErrorCode;
  message: string;
} {
  return { code, message };
}
