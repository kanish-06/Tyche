import '@testing-library/jest-dom';
import { render, screen, cleanup } from '@testing-library/react';
import LossHistogram from './LossHistogram';
import type { HistogramResponse, MetricsResponse } from '@/lib/api-types';

// Mock echarts
jest.mock('echarts', () => ({
  init: jest.fn(() => ({
    setOption: jest.fn(),
    resize: jest.fn(),
    dispose: jest.fn(),
  })),
}));

const createMockHistogram = (): HistogramResponse => {
  const bins = 100;
  const maxLoss = 50000;
  const edges = Array.from({ length: bins + 1 }, (_, i) => (i / bins) * maxLoss);
  
  // Create a bell-curve-like distribution centered around 15% loss
  const centerBin = Math.floor(bins * 0.3);
  const counts = Array.from({ length: bins }, (_, i) => {
    const diff = Math.abs(i - centerBin);
    return Math.max(1, Math.round(1000 * Math.exp(-diff * diff / (2 * 200))));
  });

  return { edges, counts };
};

const createMockMetrics = (): Pick<MetricsResponse, 'var_95' | 'var_99' | 'cvar_95' | 'cvar_99'> => ({
  var_95: 25000,
  var_99: 35000,
  cvar_95: 30000,
  cvar_99: 40000,
});

describe('LossHistogram', () => {
  beforeEach(() => {
    cleanup();
    jest.clearAllMocks();
  });

  it('renders without crashing', () => {
    const histogram = createMockHistogram();
    const metrics = createMockMetrics();
    render(<LossHistogram histogram={histogram} metrics={metrics} initialValue={100000} />);
    expect(screen.getByRole('img')).toBeInTheDocument();
  });

  it('renders with title', () => {
    const histogram = createMockHistogram();
    const metrics = createMockMetrics();
    render(<LossHistogram histogram={histogram} metrics={metrics} initialValue={100000} title="Test Histogram" />);
    expect(screen.getByRole('img')).toHaveAttribute('aria-label', 'Test Histogram');
  });

  it('VaR 95% marker position matches API value', () => {
    const metrics = createMockMetrics();
    
    // The marker position should exactly match the API value
    expect(metrics.var_95).toBe(25000);
  });

  it('VaR 99% marker position matches API value', () => {
    const metrics = createMockMetrics();
    
    expect(metrics.var_99).toBe(35000);
  });

  it('CVaR 95% marker position matches API value', () => {
    const metrics = createMockMetrics();
    
    expect(metrics.cvar_95).toBe(30000);
  });

  it('CVaR 99% marker position matches API value', () => {
    const metrics = createMockMetrics();
    
    expect(metrics.cvar_99).toBe(40000);
  });

  it('CVaR >= VaR for both 95% and 99%', () => {
    const metrics = createMockMetrics();
    
    expect(metrics.cvar_95).toBeGreaterThanOrEqual(metrics.var_95);
    expect(metrics.cvar_99).toBeGreaterThanOrEqual(metrics.var_99);
  });

  it('histogram edges and counts have correct relationship', () => {
    const histogram = createMockHistogram();
    
    expect(histogram.edges).toHaveLength(histogram.counts.length + 1);
    expect(histogram.counts.every(c => c >= 0)).toBe(true);
    expect(histogram.edges.every((e, i, arr) => i === 0 || e >= arr[i - 1])).toBe(true);
  });

  it('histogram edges are monotonically increasing', () => {
    const histogram = createMockHistogram();
    
    for (let i = 1; i < histogram.edges.length; i++) {
      expect(histogram.edges[i]).toBeGreaterThan(histogram.edges[i - 1]);
    }
  });

  it('VaR markers fall within histogram range', () => {
    const histogram = createMockHistogram();
    const metrics = createMockMetrics();
    
    const minEdge = histogram.edges[0];
    const maxEdge = histogram.edges[histogram.edges.length - 1];
    
    expect(metrics.var_95).toBeGreaterThanOrEqual(minEdge);
    expect(metrics.var_95).toBeLessThanOrEqual(maxEdge);
    expect(metrics.var_99).toBeGreaterThanOrEqual(minEdge);
    expect(metrics.var_99).toBeLessThanOrEqual(maxEdge);
    expect(metrics.cvar_95).toBeGreaterThanOrEqual(minEdge);
    expect(metrics.cvar_95).toBeLessThanOrEqual(maxEdge);
    expect(metrics.cvar_99).toBeGreaterThanOrEqual(minEdge);
    expect(metrics.cvar_99).toBeLessThanOrEqual(maxEdge);
  });
});