/** Type-safe helpers for simulation request/response using generated OpenAPI types */

import type { components } from '@/lib/api-types';

/** Distribution kind enum matching backend */
export type DistributionKind = 'gaussian' | 'student_t' | 'jump';

/** Tail mixing mode enum matching backend */
export type TailMixingMode = 'path' | 'daily';

/** Drift mode enum matching backend */
export type DriftMode = 'shrunk' | 'historical' | 'risk_free';

/** Precision enum matching backend */
export type PrecisionMode = 'float32' | 'float64';

/** Device enum matching backend */
export type DeviceMode = 'auto' | 'gpu' | 'cpu';

/** Simulated distribution config */
export interface DistributionConfig {
  kind: DistributionKind;
  df?: number;
  tail_mixing?: TailMixingMode;
  jump?: {
    lam?: number;
    mu_j?: number;
    sigma_j?: number;
  };
}

/** Simulation parameters (excluding tickers/weights/shock) */
export interface SimulationParams {
  horizon_days: number;
  n_paths: number;
  distribution: DistributionConfig;
  drift_mode: DriftMode;
  precision: PrecisionMode;
  device: DeviceMode;
  seed: number;
  rebalance_every: number | null;
  put_strike_pct: number | null;
  ruin_threshold: number;
  initial_value: number;
}

/** Ticker row in the portfolio builder */
export interface TickerRow {
  id: string;
  ticker: string;
  weight: number;
}

/** Validation result for the portfolio form */
export interface ValidationResult {
  isValid: boolean;
  errors: string[];
  totalWeight: number;
  weightDeviation: number;
}

/** Default simulation parameters matching backend defaults */
export const DEFAULT_SIMULATION_PARAMS: SimulationParams = {
  horizon_days: 252,
  n_paths: 1_000_000,
  distribution: {
    kind: 'gaussian',
    df: 5,
    tail_mixing: 'path',
    jump: {
      lam: 0.5,
      mu_j: -0.1,
      sigma_j: 0.08,
    },
  },
  drift_mode: 'shrunk',
  precision: 'float32',
  device: 'auto',
  seed: 42,
  rebalance_every: null,
  put_strike_pct: null,
  ruin_threshold: 0.5,
  initial_value: 100_000,
};

/** Parameter bounds matching backend validation */
export const PARAM_BOUNDS = {
  horizon_days: { min: 1, max: 2520 },
  n_paths: { min: 1_000, max: 10_000_000 },
  seed: { min: 0, max: 2_147_483_647 },
  initial_value: { min: 0.01, max: 1e12 },
  ruin_threshold: { min: 0.01, max: 0.99 },
  rebalance_every: { min: 1, max: 2520 },
  put_strike_pct: { min: 0.01, max: 1.2 },
  df: { min: 2.01, max: 100 },
  jump_lam: { min: 0, max: 10 },
  jump_mu_j: { min: -0.5, max: 0.5 },
  jump_sigma_j: { min: 0, max: 0.5 },
  weight: { min: 0, max: 1 },
} as const;

/** Weight sum tolerance for 100% validation */
export const WEIGHT_TOLERANCE = 1e-4;

/** Ready-to-run 4-asset sample portfolio totaling exactly 100%. */
export const SAMPLE_PORTFOLIO: ReadonlyArray<{ ticker: string; weight: number }> = [
  { ticker: 'AAPL', weight: 0.35 },
  { ticker: 'MSFT', weight: 0.3 },
  { ticker: 'TLT', weight: 0.2 },
  { ticker: 'GLD', weight: 0.15 },
];

/** Create fresh TickerRow entries for the sample portfolio. */
export function createSamplePortfolioRows(): TickerRow[] {
  return SAMPLE_PORTFOLIO.map(holding => ({
    id: generateId(),
    ticker: holding.ticker,
    weight: holding.weight,
  }));
}

/** Convert form data to SimulateRequest payload */
export function toSimulateRequest(
  tickers: string[],
  weights: number[],
  params: SimulationParams
): components['schemas']['SimulateRequest'] {
  return {
    tickers,
    weights,
    horizon_days: params.horizon_days,
    n_paths: params.n_paths,
    distribution: params.distribution,
    drift_mode: params.drift_mode,
    precision: params.precision,
    device: params.device,
    seed: params.seed,
    rebalance_every: params.rebalance_every,
    put_strike_pct: params.put_strike_pct,
    ruin_threshold: params.ruin_threshold,
    initial_value: params.initial_value,
  };
}

/** Parse SimulateResponse for display */
export type SimulateResponse = components['schemas']['SimulateResponse'];

/** Generate a unique ID for a ticker row */
export function generateId(): string {
  // Simple UUID-like generator for testing; real component uses uuid package
  return `${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
}

/** Normalize ticker: uppercase, trim */
export function normalizeTicker(ticker: string): string {
  return ticker.trim().toUpperCase();
}

/** Check if tickers have duplicates (case-insensitive) */
export function hasDuplicateTickers(tickers: string[]): boolean {
  const normalized = tickers.map(normalizeTicker).filter(Boolean);
  return new Set(normalized).size !== normalized.length;
}

/** Check if any ticker is empty */
export function hasEmptyTicker(tickers: string[]): boolean {
  return tickers.some(t => !t.trim());
}

/** Calculate total weight */
export function calculateTotalWeight(rows: TickerRow[]): number {
  return rows.reduce((sum, row) => sum + row.weight, 0);
}

/** Balance weights to 100% proportionally, distributing remainder */
export function balanceWeights(rows: TickerRow[]): TickerRow[] {
  // Rows with valid tickers (non-empty)
  const rowsWithTickers = rows.filter(r => r.ticker.trim());
  // Rows with valid tickers AND positive weight
  const validRows = rowsWithTickers.filter(r => r.weight > 0);
  const totalWeight = calculateTotalWeight(validRows);

  if (validRows.length === 0 || totalWeight === 0) {
    // Split evenly among rows with tickers - ensure exact sum = 1
    const count = rowsWithTickers.length;
    if (count === 0) return rows;

    const equalWeight = 1 / count;

    // Assign equal weight to all, then fix rounding on last row
    const weights = new Array(count).fill(equalWeight);
    // Adjust last weight to make sum exactly 1
    weights[count - 1] = 1 - equalWeight * (count - 1);

    const weightMap = new Map(rowsWithTickers.map((r, i) => [r.id, weights[i]]));

    return rows.map(row => {
      if (!row.ticker.trim()) return { ...row, weight: 0 };
      return { ...row, weight: weightMap.get(row.id) ?? 0 };
    });
  }

  // Proportional rescaling with remainder distribution
  const scaled = validRows.map(row => ({
    ...row,
    weight: (row.weight / totalWeight) * 1,
  }));

  // Fix rounding: ensure sum is exactly 1 by adjusting last scaled row
  const scaledSum = scaled.reduce((s, r) => s + r.weight, 0);
  const diff = 1 - scaledSum;
  if (Math.abs(diff) > 1e-10) {
    scaled[scaled.length - 1].weight += diff;
  }

  // Map back to original rows
  // Rows with tickers but zero weight get 0
  // Rows without tickers get 0
  const scaledMap = new Map(scaled.map(r => [r.id, r.weight]));
  return rows.map(row => {
    if (!row.ticker.trim()) return { ...row, weight: 0 };
    return {
      ...row,
      weight: scaledMap.get(row.id) ?? 0,
    };
  });
}

/** Validate the portfolio form */
export function validateForm(
  rows: TickerRow[],
  params: SimulationParams
): ValidationResult {
  const errors: string[] = [];
  const tickers = rows.map(r => normalizeTicker(r.ticker)).filter(Boolean);
  const totalWeight = calculateTotalWeight(rows);
  const weightDeviation = Math.abs(totalWeight - 1);

  // Ticker validation
  if (tickers.length === 0) {
    errors.push('At least one ticker is required');
  }
  if (tickers.length > 20) {
    errors.push('Maximum 20 tickers allowed');
  }
  if (hasEmptyTicker(rows.map(r => r.ticker))) {
    errors.push('All ticker fields must be filled');
  }
  if (hasDuplicateTickers(rows.map(r => r.ticker))) {
    errors.push('Duplicate tickers are not allowed');
  }

  // Weight validation
  if (weightDeviation > WEIGHT_TOLERANCE) {
    errors.push(`Weights must total 100% (currently ${(totalWeight * 100).toFixed(2)}%)`);
  }
  rows.forEach((row, _i) => {
    if (row.ticker.trim() && (row.weight < 0 || row.weight > 1)) {
      errors.push(`Weight for ${row.ticker} must be between 0% and 100%`);
    }
  });

  // Parameter validation
  if (params.horizon_days < PARAM_BOUNDS.horizon_days.min || params.horizon_days > PARAM_BOUNDS.horizon_days.max) {
    errors.push(`Horizon must be between ${PARAM_BOUNDS.horizon_days.min} and ${PARAM_BOUNDS.horizon_days.max} days`);
  }
  if (params.n_paths < PARAM_BOUNDS.n_paths.min || params.n_paths > PARAM_BOUNDS.n_paths.max) {
    errors.push(`Paths must be between ${PARAM_BOUNDS.n_paths.min.toLocaleString()} and ${PARAM_BOUNDS.n_paths.max.toLocaleString()}`);
  }
  if (params.seed < PARAM_BOUNDS.seed.min || params.seed > PARAM_BOUNDS.seed.max) {
    errors.push(`Seed must be between ${PARAM_BOUNDS.seed.min} and ${PARAM_BOUNDS.seed.max}`);
  }
  if (params.initial_value <= PARAM_BOUNDS.initial_value.min || params.initial_value > PARAM_BOUNDS.initial_value.max) {
    errors.push(`Initial value must be between ${PARAM_BOUNDS.initial_value.min} and ${PARAM_BOUNDS.initial_value.max.toLocaleString()}`);
  }
  if (params.ruin_threshold <= PARAM_BOUNDS.ruin_threshold.min || params.ruin_threshold >= PARAM_BOUNDS.ruin_threshold.max) {
    errors.push(`Ruin threshold must be between ${(PARAM_BOUNDS.ruin_threshold.min * 100).toFixed(0)}% and ${(PARAM_BOUNDS.ruin_threshold.max * 100).toFixed(0)}%`);
  }
  if (params.rebalance_every !== null && (params.rebalance_every < PARAM_BOUNDS.rebalance_every.min || params.rebalance_every > PARAM_BOUNDS.rebalance_every.max)) {
    errors.push(`Rebalance frequency must be between ${PARAM_BOUNDS.rebalance_every.min} and ${PARAM_BOUNDS.rebalance_every.max} days`);
  }
  if (params.put_strike_pct !== null && (params.put_strike_pct < PARAM_BOUNDS.put_strike_pct.min || params.put_strike_pct > PARAM_BOUNDS.put_strike_pct.max)) {
    errors.push(`Put strike % must be between ${(PARAM_BOUNDS.put_strike_pct.min * 100).toFixed(0)}% and ${(PARAM_BOUNDS.put_strike_pct.max * 100).toFixed(0)}%`);
  }
  if (params.distribution.kind === 'student_t' && (params.distribution.df ?? 5) <= 2) {
    errors.push('Student-t degrees of freedom must be > 2');
  }
  if (params.distribution.kind === 'jump') {
    const jump = params.distribution.jump;
    if (jump && (jump.lam ?? 0.5) < 0) errors.push('Jump lambda must be >= 0');
    if (jump && (jump.lam ?? 0.5) > 10) errors.push('Jump lambda must be <= 10');
    if (jump && (jump.mu_j ?? -0.1) < -0.5) errors.push('Jump mu_j must be >= -0.5');
    if (jump && (jump.mu_j ?? -0.1) > 0.5) errors.push('Jump mu_j must be <= 0.5');
    if (jump && (jump.sigma_j ?? 0.08) < 0) errors.push('Jump sigma_j must be >= 0');
    if (jump && (jump.sigma_j ?? 0.08) > 0.5) errors.push('Jump sigma_j must be <= 0.5');
  }

  return {
    isValid: errors.length === 0,
    errors,
    totalWeight,
    weightDeviation,
  };
}