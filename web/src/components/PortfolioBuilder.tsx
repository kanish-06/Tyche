'use client';

import { useState, useCallback, useMemo } from 'react';
import {
  DEFAULT_SIMULATION_PARAMS,
  PARAM_BOUNDS,
  WEIGHT_TOLERANCE,
  SimulationParams,
  TickerRow,
  toSimulateRequest,
  type SimulateResponse,
  generateId,
  normalizeTicker,
  balanceWeights,
  validateForm,
  createSamplePortfolioRows,
} from '@/lib/simulation';
import { apiPost } from '@/lib/api-client';
import { createClientError } from '@/lib/api-errors';
import type { components } from '@/lib/api-types';
import FanChart from './FanChart';
import LossHistogram from './LossHistogram';
import StressCards from './StressCards';
import ManualShockForm from './ManualShockForm';
import TelemetryBar from './TelemetryBar';
import ErrorBanner from './ErrorBanner';
import EmptyState from './EmptyState';
import { SimulationSkeleton } from './LoadingSkeletons';

type StressTestResponse = components['schemas']['StressTestResponse'];

/** Portfolio Builder Component */
export default function PortfolioBuilder() {
  // Ticker rows state
  const [rows, setRows] = useState<TickerRow[]>(() => createSamplePortfolioRows());

  // Simulation parameters state
  const [params, setParams] = useState<SimulationParams>(DEFAULT_SIMULATION_PARAMS);

  // UI state
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<unknown>(null);
  const [lastResult, setLastResult] = useState<SimulateResponse | null>(null);
  const [stressResult, setStressResult] = useState<StressTestResponse | null>(null);

  // Validation
  const validation = useMemo(() => validateForm(rows, params), [rows, params]);

  // Typed base request for manual stress-testing from the current form state
  const baseRequest = useMemo(() => {
    if (!validation.isValid) return null;
    const activeRows = rows.filter(r => r.ticker.trim());
    const tickers = activeRows.map(r => normalizeTicker(r.ticker));
    const weights = activeRows.map(r => r.weight);
    return toSimulateRequest(tickers, weights, params);
  }, [rows, params, validation.isValid]);

  // Add a new empty ticker row
  const addRow = useCallback(() => {
    if (rows.length >= 20) return;
    setRows(prev => [...prev, { id: generateId(), ticker: '', weight: 0 }]);
  }, [rows.length]);

  // Remove a ticker row
  const removeRow = useCallback((id: string) => {
    setRows(prev => prev.filter(r => r.id !== id));
  }, []);

  // Update ticker for a row
  const updateTicker = useCallback((id: string, ticker: string) => {
    setRows(prev => prev.map(r => r.id === id ? { ...r, ticker: normalizeTicker(ticker) } : r));
  }, []);

  // Update weight for a row
  const updateWeight = useCallback((id: string, weight: number) => {
    setRows(prev => prev.map(r => r.id === id ? { ...r, weight: Math.max(0, Math.min(1, weight)) } : r));
  }, []);

  // Handle balance to 100%
  const handleBalance = useCallback(() => {
    setRows(prev => balanceWeights(prev));
  }, []);

  // Load a valid 4-asset sample portfolio totaling exactly 100%
  const handleLoadSample = useCallback(() => {
    setRows(createSamplePortfolioRows());
    setSubmitError(null);
  }, []);

  // Handle parameter changes
  const handleParamChange = useCallback(<K extends keyof SimulationParams>(
    key: K,
    value: SimulationParams[K]
  ) => {
    setParams(prev => ({ ...prev, [key]: value }));
  }, []);

  // Handle nested distribution changes
  const handleDistributionChange = useCallback(<K extends keyof SimulationParams['distribution']>(
    key: K,
    value: SimulationParams['distribution'][K]
  ) => {
    setParams(prev => ({
      ...prev,
      distribution: { ...prev.distribution, [key]: value },
    }));
  }, []);

  // Handle nested jump param changes
  const handleJumpParamChange = useCallback(<K extends keyof NonNullable<SimulationParams['distribution']['jump']>>(
    key: K,
    value: NonNullable<SimulationParams['distribution']['jump']>[K]
  ) => {
    setParams(prev => ({
      ...prev,
      distribution: {
        ...prev.distribution,
        jump: { ...prev.distribution.jump, [key]: value },
      },
    }));
  }, []);

  // Run simulation
  const runSimulation = useCallback(async () => {
    if (!validation.isValid) {
      setSubmitError(createClientError('VALIDATION', validation.errors.join('; ')));
      return;
    }

    setIsSubmitting(true);
    setSubmitError(null);

    try {
      const tickers = rows.map(r => normalizeTicker(r.ticker)).filter(Boolean);
      const weights = rows.filter(r => r.ticker.trim()).map(r => r.weight);
      const request = toSimulateRequest(tickers, weights, params);

      const response = await apiPost<SimulateResponse>('/simulate', request);
      setLastResult(response);
      setStressResult(null);
    } catch (err) {
      setSubmitError(err);
    } finally {
      setIsSubmitting(false);
    }
  }, [rows, params, validation]);

  // Submit simulation
  const handleSubmit = useCallback((e: React.FormEvent) => {
    e.preventDefault();
    void runSimulation();
  }, [runSimulation]);

  // Weight input change handler (handles both slider and number input)
  const handleWeightChange = useCallback((id: string, value: number) => {
    // Clamp to [0, 1]
    const clamped = Math.max(0, Math.min(1, value));
    updateWeight(id, clamped);
  }, [updateWeight]);

  // Format weight as percentage
  const formatWeight = (weight: number) => `${(weight * 100).toFixed(2)}%`;

  // Total weight display
  const totalWeight = validation.totalWeight;
  const totalWeightPct = (totalWeight * 100).toFixed(2);
  const isWeightValid = validation.weightDeviation <= WEIGHT_TOLERANCE;

  return (
    <div className="tyche-shell w-full max-w-7xl mx-auto p-4 md:p-8 space-y-8 font-body">
      {/* Header */}
      <header className="tyche-header flex flex-col md:flex-row md:items-center md:justify-between gap-4 pb-4 border-b border-line">
        <div className="tyche-header-title">
          <h1 className="font-display text-3xl md:text-4xl font-normal text-ink">Tyche</h1>
          <p className="text-muted mt-1">Configure your portfolio and run Monte Carlo simulation</p>
        </div>
        <div className="tyche-header-actions flex items-center gap-4">
          {/* Live total weight indicator */}
          <div className={`tyche-total-weight flex items-center gap-2 px-4 py-2 rounded-lg border font-mono text-lg tabular-nums ${
            isWeightValid ? 'bg-verdigris/10 border-verdigris text-verdigris' : 'bg-tyrian/10 border-tyrian text-tyrian'
          }`}>
            <span className="text-muted">Total Weight:</span>
            <span className="font-semibold">{totalWeightPct}%</span>
            {totalWeight > 0 && totalWeight !== 1 && (
              <span className="text-xs text-muted">
                ({isWeightValid ? '✓' : `Δ ${(Math.abs(totalWeight - 1) * 100).toFixed(4)}%`})
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={handleBalance}
            disabled={rows.filter(r => r.ticker.trim()).length === 0}
            className="bg-gilt text-white px-4 py-2 rounded-lg font-medium hover:opacity-90 disabled:opacity-50 disabled:cursor-not-allowed transition-opacity"
          >
            Balance to 100%
          </button>
        </div>
      </header>

      {/* Main content grid */}
      <div className="tyche-main-grid grid gap-8 lg:grid-cols-3">
        {/* Left column: Ticker rows */}
        <section className="tyche-primary-column lg:col-span-2 space-y-4" aria-label="Portfolio configuration">
          <h2 className="font-display text-xl font-normal text-ink">Portfolio Holdings</h2>

          <form onSubmit={handleSubmit} className="space-y-4" noValidate>
            {/* Ticker rows */}
            <div className="space-y-3" role="list" aria-label="Portfolio holdings">
              {rows.map((row, index) => (
                <TickerRowComponent
                  key={row.id}
                  row={row}
                  index={index}
                  totalRows={rows.length}
                  isWeightValid={isWeightValid}
                  onTickerChange={updateTicker}
                  onWeightChange={handleWeightChange}
                  onRemove={removeRow}
                  formatWeight={formatWeight}
                />
              ))}
            </div>

            {/* Add ticker button */}
            {rows.length < 20 && (
              <button
                type="button"
                onClick={addRow}
                className="w-full md:w-auto bg-surface border border-line text-ink px-4 py-2 rounded-lg font-medium hover:bg-bg focus-visible:outline-verdigris transition-colors flex items-center gap-2"
              >
                <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
                </svg>
                Add Ticker
              </button>
            )}

            {/* Validation errors */}
            {!validation.isValid && (
              <div className="bg-tyrian/10 border border-tyrian text-tyrian rounded-lg p-4 text-sm" role="alert">
                <ul className="list-disc list-inside space-y-1">
                  {validation.errors.map((err, i) => (
                    <li key={i}>{err}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* Simulation Parameters */}
            <SimulationParamsPanel
              params={params}
              onParamChange={handleParamChange}
              onDistributionChange={handleDistributionChange}
              onJumpParamChange={handleJumpParamChange}
            />

            {/* Submit button */}
            <div className="pt-4 border-t border-line">
              <button
                type="submit"
                disabled={!validation.isValid || isSubmitting}
                className="w-full md:w-auto bg-verdigris text-white px-8 py-3 rounded-lg font-medium text-lg hover:opacity-90 disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-verdigris transition-opacity"
              >
                {isSubmitting ? (
                  <span className="flex items-center gap-2">
                    <svg className="animate-spin h-5 w-5" viewBox="0 0 24 24">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                    </svg>
                    Running simulation...
                  </span>
                ) : (
                  'Run Simulation'
                )}
              </button>
              <p className="text-muted text-sm mt-2">
                {validation.isValid ? 'Ready to simulate' : 'Fix validation errors above to enable'}
              </p>
            </div>
          </form>
        </section>

        {/* Right column: Results / Help */}
        <section className="tyche-secondary-column space-y-4" aria-label="Simulation results and stress testing">
          {isSubmitting ? (
            <SimulationSkeleton />
          ) : lastResult ? (
            <SimulationResults result={lastResult} initialValue={params.initial_value} />
          ) : (
            <EmptyState onLoadSample={handleLoadSample} />
          )}

          {/* Error display */}
          {submitError !== null && (
            <ErrorBanner
              error={submitError}
              title="Simulation failed"
              onRetry={runSimulation}
            />
          )}

          {/* Manual stress form */}
          {baseRequest && (
            <ManualShockForm baseRequest={baseRequest} onResult={setStressResult} />
          )}
        </section>
      </div>

      {/* Stress test results */}
      {stressResult && (
        <section className="tyche-stress-section space-y-4" aria-label="Stress test results">
          <h2 className="font-display text-xl font-normal text-ink">Stress Test Results</h2>
          <StressCards result={stressResult} />
          <TelemetryBar
            telemetry={stressResult.stressed.telemetry}
            dataSource={stressResult.stressed.data_source}
          />
        </section>
      )}

      {/* Footer */}
      <footer className="tyche-footer text-center text-muted text-sm py-8 border-t border-line">
        <p>Educational project. Not investment advice.</p>
        <p className="mt-1">Tyche Risk Engine — GPU-accelerated Monte Carlo simulation</p>
      </footer>
    </div>
  );
}

/** Individual ticker row component */
interface TickerRowComponentProps {
  row: TickerRow;
  index: number;
  totalRows: number;
  isWeightValid: boolean;
  onTickerChange: (id: string, ticker: string) => void;
  onWeightChange: (id: string, weight: number) => void;
  onRemove: (id: string) => void;
  formatWeight: (weight: number) => string;
}

function TickerRowComponent({
  row,
  index,
  totalRows,
  isWeightValid,
  onTickerChange,
  onWeightChange,
  onRemove,
  formatWeight,
}: TickerRowComponentProps) {
  const weightPercent = row.weight * 100;

  return (
    <div className="tyche-card bg-surface border border-line rounded-lg p-4 space-y-3" role="listitem">
      <div className="tyche-ticker-row flex items-center gap-3">
        <span className="tyche-ticker-index text-muted text-sm font-mono tabular-nums w-8 text-right">{index + 1}.</span>

        {/* Ticker input */}
        <div className="tyche-ticker-field flex-1 max-w-xs">
          <label htmlFor={`ticker-${row.id}`} className="sr-only">Ticker</label>
          <input
            id={`ticker-${row.id}`}
            type="text"
            value={row.ticker}
            onChange={e => onTickerChange(row.id, e.target.value)}
            placeholder="TICKER"
            className="w-full bg-bg border border-line rounded px-3 py-2 text-ink placeholder-muted focus:outline-none focus:border-verdigris font-body text-uppercase"
            maxLength={10}
            autoComplete="off"
          />
        </div>

        {/* Weight input + slider */}
        <div className="tyche-ticker-weight flex-1 max-w-md">
          <label htmlFor={`weight-${row.id}`} className="sr-only">Weight</label>
          <div className="tyche-weight-control flex items-center gap-2">
            <input
              id={`weight-${row.id}`}
              type="number"
              value={weightPercent.toFixed(2)}
              onChange={e => {
                const val = parseFloat(e.target.value) || 0;
                onWeightChange(row.id, Math.max(0, Math.min(100, val)) / 100);
              }}
              step="0.01"
              min="0"
              max="100"
              className="tyche-weight-number w-24 bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body tabular-nums text-right"
              aria-label={`Weight for ${row.ticker || `row ${index + 1}`}`}
            />
            <span className="text-muted w-5">%</span>
            <input
              type="range"
              min="0"
              max="100"
              step="0.01"
              value={weightPercent}
              onChange={e => onWeightChange(row.id, parseFloat(e.target.value) / 100)}
              className="tyche-weight-slider flex-1 h-2 bg-line rounded-full appearance-none accent-verdigris"
              aria-label={`Weight slider for ${row.ticker || `row ${index + 1}`}`}
            />
          </div>
        </div>

        {/* Weight display */}
        <div className={`tyche-ticker-weight-display font-mono tabular-nums text-sm ${isWeightValid ? 'text-verdigris' : 'text-tyrian'} w-20 text-right`}>
          {formatWeight(row.weight)}
        </div>

        {/* Remove button */}
        {totalRows > 1 && (
          <button
            type="button"
            onClick={() => onRemove(row.id)}
            className="tyche-icon-button p-2 text-muted hover:text-tyrian hover:bg-tyrian/10 rounded transition-colors"
            aria-label={`Remove ${row.ticker || `row ${index + 1}`}`}
          >
            <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
        )}
      </div>
    </div>
  );
}

/** Simulation Parameters Panel */
interface SimulationParamsPanelProps {
  params: SimulationParams;
  onParamChange: <K extends keyof SimulationParams>(key: K, value: SimulationParams[K]) => void;
  onDistributionChange: <K extends keyof SimulationParams['distribution']>(key: K, value: SimulationParams['distribution'][K]) => void;
  onJumpParamChange: <K extends keyof NonNullable<SimulationParams['distribution']['jump']>>(key: K, value: NonNullable<SimulationParams['distribution']['jump']>[K]) => void;
}

function SimulationParamsPanel({
  params,
  onParamChange,
  onDistributionChange,
  onJumpParamChange,
}: SimulationParamsPanelProps) {
  const dist = params.distribution;
  const isStudentT = dist.kind === 'student_t';
  const isJump = dist.kind === 'jump';

  return (
    <fieldset className="tyche-card bg-surface border border-line rounded-lg p-4 space-y-4">
      <legend className="font-display text-lg font-normal text-ink">Simulation Parameters</legend>

      <div className="tyche-params-grid grid gap-4 md:grid-cols-2">
        {/* Horizon */}
        <div>
          <label htmlFor="horizon_days" className="block text-sm font-medium text-ink mb-1">Horizon (days)</label>
          <input
            id="horizon_days"
            type="number"
            value={params.horizon_days}
            onChange={e => onParamChange('horizon_days', parseInt(e.target.value) || 1)}
            min={PARAM_BOUNDS.horizon_days.min}
            max={PARAM_BOUNDS.horizon_days.max}
            className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body tabular-nums"
          />
        </div>

        {/* Paths */}
        <div>
          <label htmlFor="n_paths" className="block text-sm font-medium text-ink mb-1">Number of Paths</label>
          <input
            id="n_paths"
            type="number"
            value={params.n_paths}
            onChange={e => onParamChange('n_paths', parseInt(e.target.value) || 1000)}
            min={PARAM_BOUNDS.n_paths.min}
            max={PARAM_BOUNDS.n_paths.max}
            step={1000}
            className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body tabular-nums"
          />
        </div>

        {/* Initial Value */}
        <div>
          <label htmlFor="initial_value" className="block text-sm font-medium text-ink mb-1">Initial Value ($)</label>
          <input
            id="initial_value"
            type="number"
            value={params.initial_value}
            onChange={e => onParamChange('initial_value', parseFloat(e.target.value) || 100000)}
            min={PARAM_BOUNDS.initial_value.min}
            max={PARAM_BOUNDS.initial_value.max}
            step={1000}
            className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body tabular-nums"
          />
        </div>

        {/* Seed */}
        <div>
          <label htmlFor="seed" className="block text-sm font-medium text-ink mb-1">Random Seed</label>
          <input
            id="seed"
            type="number"
            value={params.seed}
            onChange={e => onParamChange('seed', parseInt(e.target.value) || 42)}
            min={PARAM_BOUNDS.seed.min}
            max={PARAM_BOUNDS.seed.max}
            className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body tabular-nums"
          />
        </div>

        {/* Distribution Kind */}
        <div>
          <label htmlFor="distribution_kind" className="block text-sm font-medium text-ink mb-1">Return Distribution</label>
          <select
            id="distribution_kind"
            value={dist.kind}
            onChange={e => onDistributionChange('kind', e.target.value as DistributionKind)}
            className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body"
          >
            <option value="gaussian">Gaussian (Normal)</option>
            <option value="student_t">Student-t (Fat Tails)</option>
            <option value="jump">Jump-Diffusion (Crashes)</option>
          </select>
        </div>

        {/* Drift Mode */}
        <div>
          <label htmlFor="drift_mode" className="block text-sm font-medium text-ink mb-1">Drift Mode</label>
          <select
            id="drift_mode"
            value={params.drift_mode}
            onChange={e => onParamChange('drift_mode', e.target.value as DriftMode)}
            className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body"
          >
            <option value="shrunk">Shrunk (0.5×hist + 0.5×rf)</option>
            <option value="historical">Historical</option>
            <option value="risk_free">Risk-Free</option>
          </select>
        </div>

        {/* Precision */}
        <div>
          <label htmlFor="precision" className="block text-sm font-medium text-ink mb-1">Precision</label>
          <select
            id="precision"
            value={params.precision}
            onChange={e => onParamChange('precision', e.target.value as PrecisionMode)}
            className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body"
          >
            <option value="float32">float32 (Fast)</option>
            <option value="float64">float64 (Accurate)</option>
          </select>
        </div>

        {/* Device */}
        <div>
          <label htmlFor="device" className="block text-sm font-medium text-ink mb-1">Device</label>
          <select
            id="device"
            value={params.device}
            onChange={e => onParamChange('device', e.target.value as DeviceMode)}
            className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body"
          >
            <option value="auto">Auto</option>
            <option value="gpu">GPU</option>
            <option value="cpu">CPU</option>
          </select>
        </div>

        {/* Student-t specific */}
        {isStudentT && (
          <div>
            <label htmlFor="df" className="block text-sm font-medium text-ink mb-1">Degrees of Freedom (ν)</label>
            <input
              id="df"
              type="number"
              value={dist.df ?? 5}
              onChange={e => onDistributionChange('df', parseFloat(e.target.value) || 5)}
              min={PARAM_BOUNDS.df.min}
              max={PARAM_BOUNDS.df.max}
              step={0.1}
              className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body tabular-nums"
            />
          </div>
        )}

        {/* Student-t tail mixing */}
        {isStudentT && (
          <div>
            <label htmlFor="tail_mixing" className="block text-sm font-medium text-ink mb-1">Tail Mixing</label>
            <select
              id="tail_mixing"
              value={dist.tail_mixing ?? 'path'}
              onChange={e => onDistributionChange('tail_mixing', e.target.value as TailMixingMode)}
              className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body"
            >
              <option value="path">Path (shared across steps)</option>
              <option value="daily">Daily (independent each step)</option>
            </select>
          </div>
        )}

        {/* Jump-diffusion specific */}
        {isJump && (
          <>
            <div>
              <label htmlFor="jump_lam" className="block text-sm font-medium text-ink mb-1">Jump Lambda (λ)</label>
              <input
                id="jump_lam"
                type="number"
                value={dist.jump?.lam ?? 0.5}
                onChange={e => onJumpParamChange('lam', parseFloat(e.target.value) || 0.5)}
                min={PARAM_BOUNDS.jump_lam.min}
                max={PARAM_BOUNDS.jump_lam.max}
                step={0.1}
                className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="jump_mu_j" className="block text-sm font-medium text-ink mb-1">Jump Mu (μ_J)</label>
              <input
                id="jump_mu_j"
                type="number"
                value={dist.jump?.mu_j ?? -0.1}
                onChange={e => onJumpParamChange('mu_j', parseFloat(e.target.value) || -0.1)}
                min={PARAM_BOUNDS.jump_mu_j.min}
                max={PARAM_BOUNDS.jump_mu_j.max}
                step={0.01}
                className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="jump_sigma_j" className="block text-sm font-medium text-ink mb-1">Jump Sigma (σ_J)</label>
              <input
                id="jump_sigma_j"
                type="number"
                value={dist.jump?.sigma_j ?? 0.08}
                onChange={e => onJumpParamChange('sigma_j', parseFloat(e.target.value) || 0.08)}
                min={PARAM_BOUNDS.jump_sigma_j.min}
                max={PARAM_BOUNDS.jump_sigma_j.max}
                step={0.01}
                className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body tabular-nums"
              />
            </div>
          </>
        )}

        {/* Rebalance */}
        <div>
          <label htmlFor="rebalance_every" className="block text-sm font-medium text-ink mb-1">Rebalance Every (days, optional)</label>
          <input
            id="rebalance_every"
            type="number"
            value={params.rebalance_every ?? ''}
            onChange={e => {
              const val = e.target.value;
              onParamChange('rebalance_every', val ? parseInt(val) : null);
            }}
            min={PARAM_BOUNDS.rebalance_every.min}
            max={PARAM_BOUNDS.rebalance_every.max}
            placeholder="None (buy & hold)"
            className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body tabular-nums"
          />
        </div>

        {/* Put Strike */}
        <div>
          <label htmlFor="put_strike_pct" className="block text-sm font-medium text-ink mb-1">Protective Put Strike % (optional)</label>
          <input
            id="put_strike_pct"
            type="number"
            value={params.put_strike_pct ?? ''}
            onChange={e => {
              const val = e.target.value;
              onParamChange('put_strike_pct', val ? parseFloat(val) : null);
            }}
            min={PARAM_BOUNDS.put_strike_pct.min}
            max={PARAM_BOUNDS.put_strike_pct.max}
            step={0.01}
            placeholder="None"
            className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body tabular-nums"
          />
        </div>

        {/* Ruin Threshold */}
        <div>
          <label htmlFor="ruin_threshold" className="block text-sm font-medium text-ink mb-1">Ruin Threshold</label>
          <input
            id="ruin_threshold"
            type="number"
            value={params.ruin_threshold}
            onChange={e => onParamChange('ruin_threshold', parseFloat(e.target.value) || 0.5)}
            min={PARAM_BOUNDS.ruin_threshold.min}
            max={PARAM_BOUNDS.ruin_threshold.max}
            step={0.01}
            className="w-full bg-bg border border-line rounded px-3 py-2 text-ink focus:outline-none focus:border-verdigris font-body tabular-nums"
          />
        </div>
      </div>
    </fieldset>
  );
}

/** Simulation Results Display */
interface SimulationResultsProps {
  result: SimulateResponse;
  initialValue: number;
}

function SimulationResults({ result, initialValue }: SimulationResultsProps) {
  const { metrics, fan, histogram, telemetry, data_source } = result;

  // Compute fixed y-axis range for fan chart (apples-to-apples comparison)
  const fanMin = Math.min(...fan.p5, ...fan.p95, initialValue * 0.5);
  const fanMax = Math.max(...fan.p5, ...fan.p95, initialValue * 1.5);
  const yAxisRange: [number, number] = [Math.floor(fanMin / 10000) * 10000, Math.ceil(fanMax / 10000) * 10000];

  return (
    <div className="tyche-results bg-surface border border-line rounded-lg p-4 space-y-4">
      <div className="tyche-results-header flex items-center justify-between">
        <h3 className="font-display text-lg font-normal text-ink">Results</h3>
        <span className={`px-2 py-1 rounded text-xs font-medium ${
          data_source === 'live' ? 'bg-verdigris/10 text-verdigris' :
          data_source === 'cache' ? 'bg-gilt/10 text-gilt' :
          data_source === 'stale_cache' ? 'bg-bronze/10 text-bronze' :
          'bg-tyrian/10 text-tyrian'
        }`}>
          {data_source.replace('_', ' ')}
        </span>
      </div>

      {/* Key metrics grid */}
      <div className="tyche-metric-grid grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        <MetricCard label="VaR 95%" value={metrics.var_95} format="currency" color="verdigris" />
        <MetricCard label="CVaR 95%" value={metrics.cvar_95} format="currency" color="verdigris" />
        <MetricCard label="VaR 99%" value={metrics.var_99} format="currency" color="tyrian" />
        <MetricCard label="CVaR 99%" value={metrics.cvar_99} format="currency" color="tyrian" />
        <MetricCard label="P(Loss)" value={metrics.prob_loss} format="percent" color="tyrian" />
        <MetricCard label="P(Ruin)" value={metrics.prob_ruin} format="percent" color="tyrian" />
        <MetricCard label="P10" value={metrics.p10} format="currency" color="muted" />
        <MetricCard label="P50" value={metrics.p50} format="currency" color="gilt" />
        <MetricCard label="P90" value={metrics.p90} format="currency" color="verdigris" />
        <MetricCard label="MDD P50" value={metrics.mdd_p50} format="percent" color="muted" />
        <MetricCard label="MDD P95" value={metrics.mdd_p95} format="percent" color="tyrian" />
        <MetricCard label="MDD P99" value={metrics.mdd_p99} format="percent" color="tyrian" />
      </div>

      {/* Charts */}
      <div className="tyche-chart-grid grid gap-6 lg:grid-cols-2">
        <FanChart fan={fan} initialValue={initialValue} yAxisRange={yAxisRange} title="Portfolio Value Fan Chart" />
        <LossHistogram histogram={histogram} metrics={metrics} initialValue={initialValue} title="Loss Distribution" />
      </div>

      {/* Component CVaR */}
      {metrics.component_cvar_95.length > 0 && (
        <div className="pt-4 border-t border-line">
          <h4 className="font-display text-sm font-normal text-ink mb-2">Component CVaR 95%</h4>
          <div className="space-y-1">
            {metrics.component_cvar_95.map((comp, i) => (
              <div key={i} className="flex justify-between text-sm">
                <span className="text-muted">{comp.name}</span>
                <span className={`font-body tabular-nums ${comp.value < 0 ? 'text-verdigris' : 'text-tyrian'}`}>
                  {comp.value >= 0 ? '$' : '-$'}{Math.abs(comp.value).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Telemetry */}
      <TelemetryBar telemetry={telemetry} dataSource={data_source} />
    </div>
  );
}

/** Metric Card Component */
interface MetricCardProps {
  label: string;
  value: number | null;
  format: 'currency' | 'percent';
  color: 'verdigris' | 'gilt' | 'tyrian' | 'muted';
}

function MetricCard({ label, value, format, color }: MetricCardProps) {
  const colorClass = `text-${color}`;
  const formattedValue = value === null
    ? '—'
    : format === 'currency'
      ? `$${value.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
      : `${(value * 100).toFixed(2)}%`;

  return (
    <div className="tyche-metric-card bg-bg/50 border border-line rounded-lg p-3">
      <div className="text-xs text-muted uppercase tracking-wide">{label}</div>
      <div className={`font-body tabular-nums text-lg font-semibold ${colorClass} mt-1`}>{formattedValue}</div>
    </div>
  );
}

// Import types for the component
import type { DistributionKind, TailMixingMode, DriftMode, PrecisionMode, DeviceMode } from '@/lib/simulation';