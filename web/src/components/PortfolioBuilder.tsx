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
    <div className="tyche-shell font-body">
      {/* Header */}
      <header className="tyche-header">
        <div className="tyche-header-title">
          <h1 className="font-display">Tyche</h1>
          <p>Configure your portfolio and run Monte Carlo simulation</p>
        </div>
        <div className="tyche-header-actions">
          {/* Live total weight indicator */}
          <div
            className={`tyche-total-weight tabular-nums ${isWeightValid ? 'is-valid' : 'is-invalid'}`}
          >
            <span className="tyche-total-weight-label">Total Weight:</span>
            <span className="tyche-total-weight-value">{totalWeightPct}%</span>
            {totalWeight > 0 && totalWeight !== 1 && (
              <span className="tyche-total-weight-delta">
                ({isWeightValid ? '✓' : `Δ ${(Math.abs(totalWeight - 1) * 100).toFixed(4)}%`})
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={handleBalance}
            disabled={rows.filter(r => r.ticker.trim()).length === 0}
            className="tyche-btn tyche-btn-primary"
          >
            Balance to 100%
          </button>
        </div>
      </header>

      {/* Main content grid */}
      <div className="tyche-main-grid">
        {/* Left column: Ticker rows */}
        <section className="tyche-primary-column" aria-label="Portfolio configuration">
          <h2 className="font-display tyche-section-heading">Portfolio Holdings</h2>

          <form onSubmit={handleSubmit} className="tyche-builder-form" noValidate>
            {/* Ticker rows */}
            <div className="tyche-holdings-list" role="list" aria-label="Portfolio holdings">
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
                className="tyche-btn tyche-btn-secondary tyche-btn-block"
              >
                <svg
                  className="tyche-btn-icon"
                  fill="none"
                  stroke="currentColor"
                  viewBox="0 0 24 24"
                  aria-hidden="true"
                  focusable="false"
                >
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
                </svg>
                Add Ticker
              </button>
            )}

            {/* Validation errors */}
            {!validation.isValid && (
              <div className="tyche-validation-errors" role="alert">
                <ul>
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
            <div className="tyche-params-actions">
              <button
                type="submit"
                disabled={!validation.isValid || isSubmitting}
                className="tyche-btn tyche-btn-verdigris tyche-btn-block"
              >
                {isSubmitting ? (
                  <span className="tyche-btn-inline">
                    <svg className="tyche-spinner" viewBox="0 0 24 24" aria-hidden="true">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                    </svg>
                    Running simulation...
                  </span>
                ) : (
                  'Run Simulation'
                )}
              </button>
              <p className="tyche-form-status">
                {validation.isValid ? 'Ready to simulate' : 'Fix validation errors above to enable'}
              </p>
            </div>
          </form>
        </section>

        {/* Right column: Results / Help */}
        <section className="tyche-secondary-column" aria-label="Simulation results and stress testing">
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

          {/* Manual stress form: only available once a baseline simulation exists */}
          {lastResult && baseRequest && (
            <ManualShockForm baseRequest={baseRequest} onResult={setStressResult} />
          )}
        </section>
      </div>

      {/* Stress test results */}
      {stressResult && (
        <section className="tyche-stress-section" aria-label="Stress test results">
          <h2 className="font-display tyche-section-heading">Stress Test Results</h2>
          <StressCards result={stressResult} />
          <TelemetryBar
            telemetry={stressResult.stressed.telemetry}
            dataSource={stressResult.stressed.data_source}
          />
        </section>
      )}

      {/* Footer */}
      <footer className="tyche-footer">
        <p>Educational project. Not investment advice.</p>
        <p>Tyche Risk Engine — GPU-accelerated Monte Carlo simulation</p>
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
    <div className="tyche-card tyche-ticker-card" role="listitem">
      <div className="tyche-ticker-row">
        <span className="tyche-ticker-index tabular-nums">{index + 1}.</span>

        {/* Ticker input */}
        <div className="tyche-ticker-field">
          <label htmlFor={`ticker-${row.id}`} className="sr-only">Ticker</label>
          <input
            id={`ticker-${row.id}`}
            type="text"
            value={row.ticker}
            onChange={e => onTickerChange(row.id, e.target.value)}
            placeholder="TICKER"
            className="tyche-input"
            maxLength={10}
            autoComplete="off"
          />
        </div>

        {/* Weight input + slider */}
        <div className="tyche-ticker-weight">
          <label htmlFor={`weight-${row.id}`} className="sr-only">Weight</label>
          <div className="tyche-weight-control">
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
              className="tyche-weight-number tabular-nums"
              aria-label={`Weight for ${row.ticker || `row ${index + 1}`}`}
            />
            <span className="tyche-weight-suffix" aria-hidden="true">%</span>
            <input
              type="range"
              min="0"
              max="100"
              step="0.01"
              value={weightPercent}
              onChange={e => onWeightChange(row.id, parseFloat(e.target.value) / 100)}
              className="tyche-weight-slider"
              aria-label={`Weight slider for ${row.ticker || `row ${index + 1}`}`}
            />
          </div>
        </div>

        {/* Weight display */}
        <div
          className={`tyche-ticker-weight-display tabular-nums ${
            isWeightValid ? 'text-verdigris' : 'text-tyrian'
          }`}
        >
          {formatWeight(row.weight)}
        </div>

        {/* Remove button */}
        {totalRows > 1 && (
          <button
            type="button"
            onClick={() => onRemove(row.id)}
            className="tyche-icon-button"
            aria-label={`Remove ${row.ticker || `row ${index + 1}`}`}
          >
            <svg fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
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
    <section className="tyche-panel" aria-labelledby="simulation-parameters-title">
      <h3 id="simulation-parameters-title" className="tyche-panel-title">Simulation Parameters</h3>

      <div className="tyche-params-grid">
        {/* Horizon */}
        <div className="tyche-field">
          <label htmlFor="horizon_days" className="tyche-label">Horizon (days)</label>
          <input
            id="horizon_days"
            type="number"
            value={params.horizon_days}
            onChange={e => onParamChange('horizon_days', parseInt(e.target.value) || 1)}
            min={PARAM_BOUNDS.horizon_days.min}
            max={PARAM_BOUNDS.horizon_days.max}
            className="tyche-input tabular-nums"
          />
        </div>

        {/* Paths */}
        <div className="tyche-field">
          <label htmlFor="n_paths" className="tyche-label">Number of Paths</label>
          <input
            id="n_paths"
            type="number"
            value={params.n_paths}
            onChange={e => onParamChange('n_paths', parseInt(e.target.value) || 1000)}
            min={PARAM_BOUNDS.n_paths.min}
            max={PARAM_BOUNDS.n_paths.max}
            step={1000}
            className="tyche-input tabular-nums"
          />
        </div>

        {/* Initial Value */}
        <div className="tyche-field">
          <label htmlFor="initial_value" className="tyche-label">Initial Value ($)</label>
          <input
            id="initial_value"
            type="number"
            value={params.initial_value}
            onChange={e => onParamChange('initial_value', parseFloat(e.target.value) || 100000)}
            min={PARAM_BOUNDS.initial_value.min}
            max={PARAM_BOUNDS.initial_value.max}
            step={1000}
            className="tyche-input tabular-nums"
          />
        </div>

        {/* Seed */}
        <div className="tyche-field">
          <label htmlFor="seed" className="tyche-label">Random Seed</label>
          <input
            id="seed"
            type="number"
            value={params.seed}
            onChange={e => onParamChange('seed', parseInt(e.target.value) || 42)}
            min={PARAM_BOUNDS.seed.min}
            max={PARAM_BOUNDS.seed.max}
            className="tyche-input tabular-nums"
          />
        </div>

        {/* Distribution Kind */}
        <div className="tyche-field">
          <label htmlFor="distribution_kind" className="tyche-label">Return Distribution</label>
          <select
            id="distribution_kind"
            value={dist.kind}
            onChange={e => onDistributionChange('kind', e.target.value as DistributionKind)}
            className="tyche-input"
          >
            <option value="gaussian">Gaussian (Normal)</option>
            <option value="student_t">Student-t (Fat Tails)</option>
            <option value="jump">Jump-Diffusion (Crashes)</option>
          </select>
        </div>

        {/* Drift Mode */}
        <div className="tyche-field">
          <label htmlFor="drift_mode" className="tyche-label">Drift Mode</label>
          <select
            id="drift_mode"
            value={params.drift_mode}
            onChange={e => onParamChange('drift_mode', e.target.value as DriftMode)}
            className="tyche-input"
          >
            <option value="shrunk">Shrunk (0.5×hist + 0.5×rf)</option>
            <option value="historical">Historical</option>
            <option value="risk_free">Risk-Free</option>
          </select>
        </div>

        {/* Precision */}
        <div className="tyche-field">
          <label htmlFor="precision" className="tyche-label">Precision</label>
          <select
            id="precision"
            value={params.precision}
            onChange={e => onParamChange('precision', e.target.value as PrecisionMode)}
            className="tyche-input"
          >
            <option value="float32">float32 (Fast)</option>
            <option value="float64">float64 (Accurate)</option>
          </select>
        </div>

        {/* Device */}
        <div className="tyche-field">
          <label htmlFor="device" className="tyche-label">Device</label>
          <select
            id="device"
            value={params.device}
            onChange={e => onParamChange('device', e.target.value as DeviceMode)}
            className="tyche-input"
          >
            <option value="auto">Auto</option>
            <option value="gpu">GPU</option>
            <option value="cpu">CPU</option>
          </select>
        </div>

        {/* Student-t specific */}
        {isStudentT && (
          <div className="tyche-field">
            <label htmlFor="df" className="tyche-label">Degrees of Freedom (ν)</label>
            <input
              id="df"
              type="number"
              value={dist.df ?? 5}
              onChange={e => onDistributionChange('df', parseFloat(e.target.value) || 5)}
              min={PARAM_BOUNDS.df.min}
              max={PARAM_BOUNDS.df.max}
              step={0.1}
              className="tyche-input tabular-nums"
            />
          </div>
        )}

        {/* Student-t tail mixing */}
        {isStudentT && (
          <div className="tyche-field">
            <label htmlFor="tail_mixing" className="tyche-label">Tail Mixing</label>
            <select
              id="tail_mixing"
              value={dist.tail_mixing ?? 'path'}
              onChange={e => onDistributionChange('tail_mixing', e.target.value as TailMixingMode)}
              className="tyche-input"
            >
              <option value="path">Path (shared across steps)</option>
              <option value="daily">Daily (independent each step)</option>
            </select>
          </div>
        )}

        {/* Jump-diffusion specific */}
        {isJump && (
          <>
            <div className="tyche-field">
              <label htmlFor="jump_lam" className="tyche-label">Jump Lambda (λ)</label>
              <input
                id="jump_lam"
                type="number"
                value={dist.jump?.lam ?? 0.5}
                onChange={e => onJumpParamChange('lam', parseFloat(e.target.value) || 0.5)}
                min={PARAM_BOUNDS.jump_lam.min}
                max={PARAM_BOUNDS.jump_lam.max}
                step={0.1}
                className="tyche-input tabular-nums"
              />
            </div>
            <div className="tyche-field">
              <label htmlFor="jump_mu_j" className="tyche-label">Jump Mu (μ_J)</label>
              <input
                id="jump_mu_j"
                type="number"
                value={dist.jump?.mu_j ?? -0.1}
                onChange={e => onJumpParamChange('mu_j', parseFloat(e.target.value) || -0.1)}
                min={PARAM_BOUNDS.jump_mu_j.min}
                max={PARAM_BOUNDS.jump_mu_j.max}
                step={0.01}
                className="tyche-input tabular-nums"
              />
            </div>
            <div className="tyche-field">
              <label htmlFor="jump_sigma_j" className="tyche-label">Jump Sigma (σ_J)</label>
              <input
                id="jump_sigma_j"
                type="number"
                value={dist.jump?.sigma_j ?? 0.08}
                onChange={e => onJumpParamChange('sigma_j', parseFloat(e.target.value) || 0.08)}
                min={PARAM_BOUNDS.jump_sigma_j.min}
                max={PARAM_BOUNDS.jump_sigma_j.max}
                step={0.01}
                className="tyche-input tabular-nums"
              />
            </div>
          </>
        )}

        {/* Rebalance */}
        <div className="tyche-field">
          <label htmlFor="rebalance_every" className="tyche-label">Rebalance Every (days, optional)</label>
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
            className="tyche-input tabular-nums"
          />
        </div>

        {/* Put Strike */}
        <div className="tyche-field">
          <label htmlFor="put_strike_pct" className="tyche-label">Protective Put Strike % (optional)</label>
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
            className="tyche-input tabular-nums"
          />
        </div>

        {/* Ruin Threshold */}
        <div className="tyche-field">
          <label htmlFor="ruin_threshold" className="tyche-label">Ruin Threshold</label>
          <input
            id="ruin_threshold"
            type="number"
            value={params.ruin_threshold}
            onChange={e => onParamChange('ruin_threshold', parseFloat(e.target.value) || 0.5)}
            min={PARAM_BOUNDS.ruin_threshold.min}
            max={PARAM_BOUNDS.ruin_threshold.max}
            step={0.01}
            className="tyche-input tabular-nums"
          />
        </div>
      </div>
    </section>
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
    <div className="tyche-results">
      <div className="tyche-results-header">
        <h3 className="font-display tyche-panel-title">Results</h3>
        <span className={`tyche-source-badge ${
          data_source === 'live' ? 'text-verdigris' :
          data_source === 'cache' ? 'text-gilt' :
          data_source === 'stale_cache' ? 'text-bronze' :
          'text-tyrian'
        }`}>
          {data_source.replace('_', ' ')}
        </span>
      </div>

      {/* Key metrics grid */}
      <div className="tyche-metric-grid">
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
      <div className="tyche-chart-grid">
        <FanChart fan={fan} initialValue={initialValue} yAxisRange={yAxisRange} title="Portfolio Value Fan Chart" />
        <LossHistogram histogram={histogram} metrics={metrics} initialValue={initialValue} title="Loss Distribution" />
      </div>

      {/* Component CVaR */}
      {metrics.component_cvar_95.length > 0 && (
        <div className="tyche-results-section">
          <h4 className="tyche-results-subtitle">Component CVaR 95%</h4>
          <div className="tyche-component-list">
            {metrics.component_cvar_95.map((comp, i) => (
              <div key={i} className="tyche-component-row">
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
    <div className="tyche-metric-card">
      <div className="tyche-metric-label">{label}</div>
      <div className={`tyche-metric-value ${colorClass}`}>{formattedValue}</div>
    </div>
  );
}

// Import types for the component
import type { DistributionKind, TailMixingMode, DriftMode, PrecisionMode, DeviceMode } from '@/lib/simulation';