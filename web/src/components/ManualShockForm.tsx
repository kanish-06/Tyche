'use client';

import { useRef, useState } from 'react';
import { apiPost } from '@/lib/api-client';
import { createClientError, mapApiError } from '@/lib/api-errors';
import { normalizeTicker } from '@/lib/simulation';
import type { components } from '@/lib/api-types';
import ErrorBanner from './ErrorBanner';
import { StressSkeleton } from './LoadingSkeletons';

type SimulateRequest = components['schemas']['SimulateRequest'];
type ShockSpec = components['schemas']['ShockSpec'];
type StressTestRequest = components['schemas']['StressTestRequest'];
type StressTestResponse = components['schemas']['StressTestResponse'];
type Target = components['schemas']['Target'];
type ShockScope = NonNullable<Target['scope']>;
type ShockPath = NonNullable<ShockSpec['shock_path']>;

export interface CorrOverrideInput {
  id: string;
  a: string;
  b: string;
  rho: number;
}

export interface ManualShockValues {
  scope: ShockScope;
  targetValue: string;
  priceShock: number;
  driftShift: number;
  volMult: number;
  shockPath: ShockPath;
  corrBlend: number;
  corrOverrides: CorrOverrideInput[];
}

export const DEFAULT_MANUAL_SHOCK_VALUES: ManualShockValues = {
  scope: 'all',
  targetValue: '',
  priceShock: -0.2,
  driftShift: 0,
  volMult: 1,
  shockPath: 'instant',
  corrBlend: 0,
  corrOverrides: [],
};

function parseNumberInput(raw: string): number {
  return raw.trim() === '' ? Number.NaN : Number(raw);
}

function buildTarget(values: ManualShockValues): Target {
  if (values.scope === 'all') {
    return { scope: 'all' };
  }
  const trimmed = values.targetValue.trim();
  const value = values.scope === 'ticker' ? normalizeTicker(trimmed) : trimmed;
  return { scope: values.scope, value };
}

function buildCorrOverrides(values: ManualShockValues): components['schemas']['CorrOverride'][] {
  return values.corrOverrides
    .map(row => ({
      a: normalizeTicker(row.a),
      b: normalizeTicker(row.b),
      rho: row.rho,
    }))
    .filter(row => row.a !== '' && row.b !== '');
}

/** Build the ShockSpec payload matching api-types.ts schemas. */
export function buildShockSpec(values: ManualShockValues): ShockSpec {
  return {
    shocks: [
      {
        target: buildTarget(values),
        price_shock: values.priceShock,
        drift_shift: values.driftShift,
        vol_mult: values.volMult,
      },
    ],
    shock_path: values.shockPath,
    corr_blend: values.corrBlend,
    corr_overrides: buildCorrOverrides(values),
  };
}

/** Build the full POST /stress-test payload. */
export function buildStressTestRequest(
  baseRequest: SimulateRequest,
  values: ManualShockValues
): StressTestRequest {
  return {
    base: baseRequest,
    shock: buildShockSpec(values),
  };
}

/** Validate manual shock form values against backend bounds. */
export function validateManualShockValues(values: ManualShockValues): string[] {
  const errors: string[] = [];

  if (values.scope !== 'all' && values.targetValue.trim() === '') {
    errors.push(`Target ${values.scope} requires a value`);
  }
  if (!Number.isFinite(values.priceShock) || values.priceShock < -0.9 || values.priceShock > 1) {
    errors.push('Price shock must be between -0.9 and 1');
  }
  if (!Number.isFinite(values.driftShift) || values.driftShift < -1 || values.driftShift > 1) {
    errors.push('Drift shift must be between -1 and 1');
  }
  if (!Number.isFinite(values.volMult) || values.volMult < 0.25 || values.volMult > 5) {
    errors.push('Volatility multiplier must be between 0.25 and 5');
  }
  if (!Number.isFinite(values.corrBlend) || values.corrBlend < 0 || values.corrBlend > 1) {
    errors.push('Correlation blend must be between 0 and 1');
  }

  values.corrOverrides.forEach((row, index) => {
    const a = row.a.trim();
    const b = row.b.trim();
    if (a === '' && b === '') return;
    if (a === '' || b === '') {
      errors.push(`Correlation override ${index + 1} needs both tickers`);
      return;
    }
    if (normalizeTicker(a) === normalizeTicker(b)) {
      errors.push(`Correlation override ${index + 1} endpoints must be distinct`);
    }
    if (!Number.isFinite(row.rho) || row.rho < -1 || row.rho > 1) {
      errors.push(`Correlation override ${index + 1} rho must be between -1 and 1`);
    }
  });

  return errors;
}

interface ManualShockFormProps {
  baseRequest: SimulateRequest;
  onResult?: (result: StressTestResponse) => void;
  onError?: (message: string) => void;
  disabled?: boolean;
  className?: string;
}

export default function ManualShockForm({
  baseRequest,
  onResult,
  onError,
  disabled = false,
  className = '',
}: ManualShockFormProps) {
  const [values, setValues] = useState<ManualShockValues>(DEFAULT_MANUAL_SHOCK_VALUES);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const overrideIdRef = useRef(0);

  function updateValues(patch: Partial<ManualShockValues>) {
    setValues(prev => ({ ...prev, ...patch }));
  }

  function addOverride() {
    overrideIdRef.current += 1;
    const id = `corr-override-${overrideIdRef.current}`;
    setValues(prev => ({
      ...prev,
      corrOverrides: [...prev.corrOverrides, { id, a: '', b: '', rho: 0 }],
    }));
  }

  function updateOverride(id: string, patch: Partial<CorrOverrideInput>) {
    setValues(prev => ({
      ...prev,
      corrOverrides: prev.corrOverrides.map(row =>
        row.id === id ? { ...row, ...patch } : row
      ),
    }));
  }

  function removeOverride(id: string) {
    setValues(prev => ({
      ...prev,
      corrOverrides: prev.corrOverrides.filter(row => row.id !== id),
    }));
  }

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault();

    const validationErrors = validateManualShockValues(values);
    if (validationErrors.length > 0) {
      const message = validationErrors.join('; ');
      setError(createClientError('VALIDATION', message));
      onError?.(message);
      return;
    }

    setIsSubmitting(true);
    setError(null);

    try {
      const request = buildStressTestRequest(baseRequest, values);
      const response = await apiPost<StressTestResponse>('/stress-test', request);
      onResult?.(response);
    } catch (err) {
      setError(err);
      const mapped = mapApiError(err);
      onError?.(mapped.detail ?? mapped.message);
    } finally {
      setIsSubmitting(false);
    }
  }

  const targetLabel = values.scope === 'ticker' ? 'Target ticker' : 'Target sector';

  return (
    <form
      onSubmit={handleSubmit}
      className={`tyche-card tyche-shock-form bg-surface border border-line rounded-lg p-4 space-y-4 ${className}`}
      aria-label="Manual shock"
      aria-busy={isSubmitting}
    >
      <div>
        <h3 className="font-display text-lg font-normal text-ink">Manual shock</h3>
        <p className="text-muted text-xs mt-1">
          Configure a stress scenario, then compare baseline and stressed risk metrics.
        </p>
      </div>

      <fieldset className="space-y-3">
        <legend className="text-sm font-medium text-ink">Target</legend>
        <div className="tyche-shock-grid grid gap-3 sm:grid-cols-2">
          <div>
            <label htmlFor="shock-scope" className="block text-sm text-ink mb-1">
              Shock target scope
            </label>
            <select
              id="shock-scope"
              value={values.scope}
              onChange={e => updateValues({ scope: e.target.value as ShockScope })}
              className="w-full bg-bg border border-line rounded px-3 py-2 text-ink font-body"
            >
              <option value="all">All assets</option>
              <option value="ticker">Ticker</option>
              <option value="sector">Sector</option>
            </select>
          </div>

          {values.scope !== 'all' && (
            <div>
              <label htmlFor="shock-target-value" className="block text-sm text-ink mb-1">
                {targetLabel}
              </label>
              <input
                id="shock-target-value"
                type="text"
                value={values.targetValue}
                onChange={e => updateValues({ targetValue: e.target.value })}
                placeholder={values.scope === 'ticker' ? 'AAPL' : 'Technology'}
                className="w-full bg-bg border border-line rounded px-3 py-2 text-ink font-body"
              />
            </div>
          )}
        </div>
      </fieldset>

      <fieldset className="space-y-3">
        <legend className="text-sm font-medium text-ink">Shock parameters</legend>
        <div className="tyche-shock-grid tyche-shock-grid-3 grid gap-3 sm:grid-cols-3">
          <div>
            <label htmlFor="shock-price" className="block text-sm text-ink mb-1">
              Price shock
            </label>
            <input
              id="shock-price"
              type="number"
              value={Number.isFinite(values.priceShock) ? values.priceShock : ''}
              onChange={e => updateValues({ priceShock: parseNumberInput(e.target.value) })}
              min={-0.9}
              max={1}
              step={0.01}
              className="w-full bg-bg border border-line rounded px-3 py-2 text-ink font-body tabular-nums"
            />
          </div>

          <div>
            <label htmlFor="shock-drift" className="block text-sm text-ink mb-1">
              Drift shift
            </label>
            <input
              id="shock-drift"
              type="number"
              value={Number.isFinite(values.driftShift) ? values.driftShift : ''}
              onChange={e => updateValues({ driftShift: parseNumberInput(e.target.value) })}
              min={-1}
              max={1}
              step={0.01}
              className="w-full bg-bg border border-line rounded px-3 py-2 text-ink font-body tabular-nums"
            />
          </div>

          <div>
            <label htmlFor="shock-vol" className="block text-sm text-ink mb-1">
              Volatility multiplier
            </label>
            <input
              id="shock-vol"
              type="number"
              value={Number.isFinite(values.volMult) ? values.volMult : ''}
              onChange={e => updateValues({ volMult: parseNumberInput(e.target.value) })}
              min={0.25}
              max={5}
              step={0.05}
              className="w-full bg-bg border border-line rounded px-3 py-2 text-ink font-body tabular-nums"
            />
          </div>
        </div>
      </fieldset>

      <fieldset className="space-y-3">
        <legend className="text-sm font-medium text-ink">Timing and correlation</legend>
        <div className="tyche-shock-grid grid gap-3 sm:grid-cols-2">
          <div>
            <label htmlFor="shock-path" className="block text-sm text-ink mb-1">
              Shock timing
            </label>
            <select
              id="shock-path"
              value={values.shockPath}
              onChange={e => updateValues({ shockPath: e.target.value as ShockPath })}
              className="w-full bg-bg border border-line rounded px-3 py-2 text-ink font-body"
            >
              <option value="instant">Instant</option>
              <option value="gradual">Gradual</option>
            </select>
          </div>

          <div>
            <label htmlFor="corr-blend" className="block text-sm text-ink mb-1">
              Correlation blend (0 to 1)
            </label>
            <input
              id="corr-blend"
              type="number"
              value={Number.isFinite(values.corrBlend) ? values.corrBlend : ''}
              onChange={e => updateValues({ corrBlend: parseNumberInput(e.target.value) })}
              min={0}
              max={1}
              step={0.05}
              className="w-full bg-bg border border-line rounded px-3 py-2 text-ink font-body tabular-nums"
            />
          </div>
        </div>

        <div className="space-y-2">
          <div className="tyche-shock-overrides-header flex items-center justify-between">
            <span className="text-sm text-ink">Correlation overrides</span>
            <button
              type="button"
              onClick={addOverride}
              disabled={values.corrOverrides.length >= 20}
              className="bg-surface border border-line text-ink px-3 py-1 rounded text-sm hover:bg-bg disabled:opacity-50"
            >
              Add correlation override
            </button>
          </div>

          {values.corrOverrides.length === 0 && (
            <p className="text-xs text-muted">No pairwise overrides.</p>
          )}

          {values.corrOverrides.map((row, index) => (
            <div key={row.id} className="tyche-override-row grid gap-2 sm:grid-cols-[1fr_1fr_120px_auto] items-end">
              <div>
                <label htmlFor={`${row.id}-a`} className="block text-xs text-muted mb-1">
                  Ticker A
                </label>
                <input
                  id={`${row.id}-a`}
                  type="text"
                  value={row.a}
                  onChange={e => updateOverride(row.id, { a: e.target.value })}
                  aria-label={`Correlation override ${index + 1} Ticker A`}
                  placeholder="AAPL"
                  className="w-full bg-bg border border-line rounded px-2 py-1.5 text-ink font-body"
                />
              </div>
              <div>
                <label htmlFor={`${row.id}-b`} className="block text-xs text-muted mb-1">
                  Ticker B
                </label>
                <input
                  id={`${row.id}-b`}
                  type="text"
                  value={row.b}
                  onChange={e => updateOverride(row.id, { b: e.target.value })}
                  aria-label={`Correlation override ${index + 1} Ticker B`}
                  placeholder="MSFT"
                  className="w-full bg-bg border border-line rounded px-2 py-1.5 text-ink font-body"
                />
              </div>
              <div>
                <label htmlFor={`${row.id}-rho`} className="block text-xs text-muted mb-1">
                  Rho
                </label>
                <input
                  id={`${row.id}-rho`}
                  type="number"
                  value={Number.isFinite(row.rho) ? row.rho : ''}
                  onChange={e => updateOverride(row.id, { rho: parseNumberInput(e.target.value) })}
                  aria-label={`Correlation override ${index + 1} Rho`}
                  min={-1}
                  max={1}
                  step={0.05}
                  className="w-full bg-bg border border-line rounded px-2 py-1.5 text-ink font-body tabular-nums"
                />
              </div>
              <button
                type="button"
                onClick={() => removeOverride(row.id)}
                aria-label={`Remove correlation override ${index + 1}`}
                className="text-sm text-muted hover:text-tyrian px-2 py-1.5"
              >
                Remove
              </button>
            </div>
          ))}
        </div>
      </fieldset>

      {error !== null && <ErrorBanner error={error} title="Stress test failed" />}

      <button
        type="submit"
        disabled={disabled || isSubmitting}
        className="tyche-btn tyche-btn-stress w-full bg-tyrian text-white px-6 py-3 rounded-lg font-medium hover:opacity-90 disabled:opacity-50 disabled:cursor-not-allowed transition-opacity"
      >
        {isSubmitting ? 'Running stress test...' : 'Stress test'}
      </button>

      {isSubmitting && <StressSkeleton />}
    </form>
  );
}
