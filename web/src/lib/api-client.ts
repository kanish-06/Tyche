/** Typed API client base configuration for Tyche web app */
const API_URL = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000';

/** Base fetch wrapper with error handling and run_id propagation */
export async function apiFetch<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const url = `${API_URL}${path}`;

  const headers: HeadersInit = {
    'Content-Type': 'application/json',
    ...options.headers,
  };

  const response = await fetch(url, {
    ...options,
    headers,
  });

  // Extract run_id for debugging/tracing
  const runId = response.headers.get('X-Run-ID');

  if (!response.ok) {
    let errorBody: unknown;
    try {
      errorBody = await response.json();
    } catch {
      errorBody = { message: response.statusText };
    }
    const error = new Error(
      `API ${response.status}: ${JSON.stringify(errorBody)}`
    ) as Error & { status: number; runId: string | null; body: unknown };
    error.status = response.status;
    error.runId = runId;
    error.body = errorBody;
    throw error;
  }

  // 204 No Content
  if (response.status === 204) {
    return undefined as T;
  }

  return response.json() as Promise<T>;
}

/** GET helper */
export function apiGet<T>(path: string): Promise<T> {
  return apiFetch<T>(path, { method: 'GET' });
}

/** POST helper */
export function apiPost<T>(path: string, body: unknown): Promise<T> {
  return apiFetch<T>(path, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}