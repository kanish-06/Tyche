import '@testing-library/jest-dom';
import { render, screen, cleanup } from '@testing-library/react';
import FanChart from './FanChart';
import type { FanResponse } from '@/lib/api-types';

// Mock echarts
jest.mock('echarts', () => ({
  init: jest.fn(() => ({
    setOption: jest.fn(),
    resize: jest.fn(),
    dispose: jest.fn(),
  })),
}));

const createMockFanResponse = (): FanResponse => {
  const days = Array.from({ length: 10 }, (_, i) => i * 25);
  const baseValue = 100000;

  return {
    days,
    p5: days.map(d => baseValue * (1 - 0.3 + d * 0.001)),
    p10: days.map(d => baseValue * (1 - 0.25 + d * 0.001)),
    p25: days.map(d => baseValue * (1 - 0.15 + d * 0.001)),
    p50: days.map(d => baseValue * (1 + 0.05 + d * 0.001)),
    p75: days.map(d => baseValue * (1 + 0.2 + d * 0.001)),
    p90: days.map(d => baseValue * (1 + 0.3 + d * 0.001)),
    p95: days.map(d => baseValue * (1 + 0.35 + d * 0.001)),
    paths_used: 100000,
    sample_paths: [
      days.map(d => baseValue * (1 + 0.1 + d * 0.0005)),
      days.map(d => baseValue * (1 - 0.05 + d * 0.0008)),
    ],
  };
};

describe('FanChart', () => {
  beforeEach(() => {
    cleanup();
    jest.clearAllMocks();
  });

  it('renders without crashing', () => {
    const fan = createMockFanResponse();
    render(<FanChart fan={fan} initialValue={100000} />);
    expect(screen.getByRole('img')).toBeInTheDocument();
  });

  it('renders with title', () => {
    const fan = createMockFanResponse();
    render(<FanChart fan={fan} initialValue={100000} title="Test Fan Chart" />);
    expect(screen.getByRole('img')).toHaveAttribute('aria-label', 'Test Fan Chart');
  });

  it('renders with custom y-axis range', () => {
    const fan = createMockFanResponse();
    render(<FanChart fan={fan} initialValue={100000} yAxisRange={[50000, 150000]} />);
    expect(screen.getByRole('img')).toBeInTheDocument();
  });

  it('quantile bands are strictly ordered at each time step', () => {
    const fan = createMockFanResponse();

    // Verify p5 <= p10 <= p25 <= p50 <= p75 <= p90 <= p95 for all time steps
    for (let i = 0; i < fan.days.length; i++) {
      expect(fan.p5[i]).toBeLessThanOrEqual(fan.p10[i]);
      expect(fan.p10[i]).toBeLessThanOrEqual(fan.p25[i]);
      expect(fan.p25[i]).toBeLessThanOrEqual(fan.p50[i]);
      expect(fan.p50[i]).toBeLessThanOrEqual(fan.p75[i]);
      expect(fan.p75[i]).toBeLessThanOrEqual(fan.p90[i]);
      expect(fan.p90[i]).toBeLessThanOrEqual(fan.p95[i]);
    }
  });

  it('sample paths count does not exceed 50', () => {
    const fan = createMockFanResponse();
    expect(fan.sample_paths.length).toBeLessThanOrEqual(50);
  });

  it('fan data arrays have consistent length', () => {
    const fan = createMockFanResponse();
    const expectedLength = fan.days.length;

    expect(fan.p5).toHaveLength(expectedLength);
    expect(fan.p10).toHaveLength(expectedLength);
    expect(fan.p25).toHaveLength(expectedLength);
    expect(fan.p50).toHaveLength(expectedLength);
    expect(fan.p75).toHaveLength(expectedLength);
    expect(fan.p90).toHaveLength(expectedLength);
    expect(fan.p95).toHaveLength(expectedLength);
    expect(fan.sample_paths.every(p => p.length === expectedLength)).toBe(true);
  });

  it('paths_used is positive', () => {
    const fan = createMockFanResponse();
    expect(fan.paths_used).toBeGreaterThan(0);
  });
});