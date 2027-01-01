import '@testing-library/jest-dom';
import { render, screen, cleanup } from '@testing-library/react';
import StressCards from './StressCards';
import type { components } from '@/lib/api-types';

type MetricsResponse = components['schemas']['MetricsResponse'];
type SimulateResponse = components['schemas']['SimulateResponse'];
type StressTestResponse = components['schemas']['StressTestResponse'];

const BASE_METRICS: MetricsResponse = {
  p10: 80000,
  p50: 100000,
  p90: 125000,
  mean_terminal: 102000,
  var_95: 10000,
  var_99: 15000,
  cvar_95: 12000,
  cvar_99: 18000,
  prob_loss: 0.35,
  prob_ruin: 0.01,
  mdd_p50: 0.08,
  mdd_p95: 0.22,
  mdd_p99: 0.31,
  component_cvar_95: [{ name: 'AAPL', value: 5000 }],
};

function makeMetrics(overrides: Partial<MetricsResponse> = {}): MetricsResponse {
  return { ...BASE_METRICS, ...overrides };
}

function makeSimulateResponse(metrics: MetricsResponse): SimulateResponse {
  return {
    run_id: 'run-test',
    data_source: 'cache',
    metrics,
    fan: {
      days: [0],
      p5: [80000],
      p10: [85000],
      p25: [95000],
      p50: [100000],
      p75: [105000],
      p90: [115000],
      p95: [120000],
      sample_paths: [[100000]],
      paths_used: 10000,
    },
    histogram: { edges: [0, 1], counts: [10] },
    drawdown_histogram: { edges: [0, 1], counts: [10] },
    telemetry: {
      device: 'cpu',
      device_name: 'Test CPU',
      elapsed_ms: 12,
      paths_per_sec: 25000,
      peak_vram_mb: 0,
      chunk_size: 10000,
      n_chunks: 1,
      precision: 'float32',
      seed: 42,
      clipped_returns: 0,
    },
    warnings: [],
  };
}

function makeStressResult(
  baselineMetrics: MetricsResponse,
  stressedMetrics: MetricsResponse,
  deltas: StressTestResponse['deltas']
): StressTestResponse {
  return {
    baseline: makeSimulateResponse(baselineMetrics),
    stressed: makeSimulateResponse(stressedMetrics),
    deltas,
    applied: {
      corr: [[1]],
      psd_repaired: false,
      repair_distance: 0,
    },
  };
}

describe('StressCards', () => {
  beforeEach(() => {
    cleanup();
  });

  it('renders baseline, stressed, and delta values from the API response', () => {
    const baseline = makeMetrics({
      var_95: 10000,
      var_99: 15000,
      cvar_95: 12000,
      cvar_99: 18000,
      prob_loss: 0.35,
      p50: 100000,
    });
    const stressed = makeMetrics({
      var_95: 15000,
      var_99: 22000,
      cvar_95: 18000,
      cvar_99: 26000,
      prob_loss: 0.5,
      p50: 80000,
    });
    const result = makeStressResult(baseline, stressed, {
      var_95: 5000,
      cvar_95: 6000,
      prob_loss: 0.15,
      p50: -20000,
    });

    render(<StressCards result={result} />);

    expect(screen.getByTestId('stress-card-var_95-baseline')).toHaveTextContent('$10,000.00');
    expect(screen.getByTestId('stress-card-var_95-stressed')).toHaveTextContent('$15,000.00');
    expect(screen.getByTestId('stress-card-var_95-delta')).toHaveTextContent('+$5,000.00');
    expect(screen.getByTestId('stress-card-var_95-delta')).toHaveAttribute('data-raw-delta', '5000');

    expect(screen.getByTestId('stress-card-var_99-delta')).toHaveTextContent('+$7,000.00');
    expect(screen.getByTestId('stress-card-cvar_95-delta')).toHaveTextContent('+$6,000.00');
    expect(screen.getByTestId('stress-card-cvar_99-delta')).toHaveTextContent('+$8,000.00');

    expect(screen.getByTestId('stress-card-prob_loss-baseline')).toHaveTextContent('35.00%');
    expect(screen.getByTestId('stress-card-prob_loss-stressed')).toHaveTextContent('50.00%');
    expect(screen.getByTestId('stress-card-prob_loss-delta')).toHaveTextContent('+15.00 pp');

    expect(screen.getByTestId('stress-card-p50-baseline')).toHaveTextContent('$100,000.00');
    expect(screen.getByTestId('stress-card-p50-stressed')).toHaveTextContent('$80,000.00');
    expect(screen.getByTestId('stress-card-p50-delta')).toHaveTextContent('-$20,000.00');
  });

  it('uses the API deltas verbatim for API delta fields', () => {
    const baseline = makeMetrics({ var_95: 10000 });
    const stressed = makeMetrics({ var_95: 15000 });
    const result = makeStressResult(baseline, stressed, {
      var_95: 4321.25,
      cvar_95: 123.45,
      prob_loss: 0.0125,
      p50: -999.5,
    });

    render(<StressCards result={result} />);

    expect(screen.getByTestId('stress-card-var_95-delta')).toHaveTextContent('+$4,321.25');
    expect(screen.getByTestId('stress-card-var_95-delta')).toHaveAttribute(
      'data-raw-delta',
      '4321.25'
    );
    expect(screen.getByTestId('stress-card-cvar_95-delta')).toHaveTextContent('+$123.45');
    expect(screen.getByTestId('stress-card-prob_loss-delta')).toHaveTextContent('+1.25 pp');
    expect(screen.getByTestId('stress-card-p50-delta')).toHaveTextContent('-$999.50');
  });

  it('renders zero deltas on an identity shock', () => {
    const metrics = makeMetrics();
    const result = makeStressResult(metrics, metrics, {
      var_95: 0,
      cvar_95: 0,
      prob_loss: 0,
      p50: 0,
    });

    render(<StressCards result={result} />);

    expect(screen.getByTestId('stress-card-var_95-delta')).toHaveTextContent('$0.00');
    expect(screen.getByTestId('stress-card-var_95-delta')).not.toHaveTextContent('+');
    expect(screen.getByTestId('stress-card-var_99-delta')).toHaveTextContent('$0.00');
    expect(screen.getByTestId('stress-card-cvar_95-delta')).toHaveTextContent('$0.00');
    expect(screen.getByTestId('stress-card-cvar_99-delta')).toHaveTextContent('$0.00');
    expect(screen.getByTestId('stress-card-prob_loss-delta')).toHaveTextContent('0.00 pp');
    expect(screen.getByTestId('stress-card-p50-delta')).toHaveTextContent('$0.00');
    expect(screen.getByTestId('stress-card-p10-delta')).toHaveTextContent('$0.00');
    expect(screen.getByTestId('stress-card-p90-delta')).toHaveTextContent('$0.00');
    expect(screen.getByTestId('stress-card-mean_terminal-delta')).toHaveTextContent('$0.00');
    expect(screen.getByTestId('stress-card-mdd_p95-delta')).toHaveTextContent('0.00 pp');
    expect(screen.getByTestId('stress-card-mdd_p99-delta')).toHaveTextContent('0.00 pp');

    expect(screen.getByTestId('stress-card-var_95-delta')).toHaveAttribute('data-raw-delta', '0');
    expect(screen.getByTestId('stress-card-prob_loss-delta')).toHaveAttribute('data-raw-delta', '0');
  });

  it('renders a dash when mean_terminal is null', () => {
    const baseline = makeMetrics({ mean_terminal: null });
    const stressed = makeMetrics({ mean_terminal: null });
    const result = makeStressResult(baseline, stressed, {
      var_95: 0,
      cvar_95: 0,
      prob_loss: 0,
      p50: 0,
    });

    render(<StressCards result={result} />);

    expect(screen.getByTestId('stress-card-mean_terminal-baseline')).toHaveTextContent('—');
    expect(screen.getByTestId('stress-card-mean_terminal-stressed')).toHaveTextContent('—');
    expect(screen.getByTestId('stress-card-mean_terminal-delta')).toHaveTextContent('—');
  });
});
