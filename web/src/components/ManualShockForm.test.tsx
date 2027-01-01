import '@testing-library/jest-dom';
import { render, screen, fireEvent, waitFor, cleanup } from '@testing-library/react';
import ManualShockForm from './ManualShockForm';
import { apiPost } from '@/lib/api-client';
import type { components } from '@/lib/api-types';

jest.mock('@/lib/api-client', () => ({
  apiPost: jest.fn(),
}));

const mockApiPost = apiPost as jest.MockedFunction<typeof apiPost>;

type SimulateRequest = components['schemas']['SimulateRequest'];
type StressTestResponse = components['schemas']['StressTestResponse'];

const BASE_REQUEST: SimulateRequest = {
  tickers: ['AAPL', 'MSFT'],
  weights: [0.6, 0.4],
  initial_value: 100000,
  horizon_days: 252,
  n_paths: 10000,
  distribution: {
    kind: 'gaussian',
    df: 5,
    tail_mixing: 'path',
    jump: { lam: 0.5, mu_j: -0.1, sigma_j: 0.08 },
  },
  drift_mode: 'shrunk',
  precision: 'float32',
  device: 'cpu',
  seed: 42,
  rebalance_every: null,
  put_strike_pct: null,
  ruin_threshold: 0.5,
};

const MOCK_RESPONSE = {
  deltas: { var_95: 0, cvar_95: 0, prob_loss: 0, p50: 0 },
} as unknown as StressTestResponse;

describe('ManualShockForm', () => {
  beforeEach(() => {
    cleanup();
    jest.clearAllMocks();
    mockApiPost.mockResolvedValue(MOCK_RESPONSE);
  });

  it('submits target, shock parameters, timing, and correlation blend/overrides', async () => {
    const onResult = jest.fn();
    render(<ManualShockForm baseRequest={BASE_REQUEST} onResult={onResult} />);

    fireEvent.change(screen.getByLabelText('Price shock'), { target: { value: '-0.25' } });
    fireEvent.change(screen.getByLabelText('Drift shift'), { target: { value: '0.02' } });
    fireEvent.change(screen.getByLabelText('Volatility multiplier'), { target: { value: '1.5' } });
    fireEvent.change(screen.getByLabelText('Shock timing'), { target: { value: 'gradual' } });
    fireEvent.change(screen.getByLabelText('Correlation blend (0 to 1)'), {
      target: { value: '0.35' },
    });

    fireEvent.click(screen.getByRole('button', { name: 'Add correlation override' }));
    fireEvent.change(screen.getByLabelText('Correlation override 1 Ticker A'), {
      target: { value: 'aapl' },
    });
    fireEvent.change(screen.getByLabelText('Correlation override 1 Ticker B'), {
      target: { value: 'msft' },
    });
    fireEvent.change(screen.getByLabelText('Correlation override 1 Rho'), {
      target: { value: '0.8' },
    });

    fireEvent.submit(screen.getByRole('form', { name: 'Manual shock' }));

    await waitFor(() => expect(mockApiPost).toHaveBeenCalledTimes(1));
    expect(mockApiPost).toHaveBeenCalledWith('/stress-test', {
      base: BASE_REQUEST,
      shock: {
        shocks: [
          {
            target: { scope: 'all' },
            price_shock: -0.25,
            drift_shift: 0.02,
            vol_mult: 1.5,
          },
        ],
        shock_path: 'gradual',
        corr_blend: 0.35,
        corr_overrides: [{ a: 'AAPL', b: 'MSFT', rho: 0.8 }],
      },
    });
    await waitFor(() => expect(onResult).toHaveBeenCalledWith(MOCK_RESPONSE));
  });

  it('scopes a shock to a ticker and normalizes the ticker value', async () => {
    render(<ManualShockForm baseRequest={BASE_REQUEST} />);

    fireEvent.change(screen.getByLabelText('Shock target scope'), { target: { value: 'ticker' } });
    fireEvent.change(screen.getByLabelText('Target ticker'), { target: { value: ' aapl ' } });
    fireEvent.submit(screen.getByRole('form', { name: 'Manual shock' }));

    await waitFor(() => expect(mockApiPost).toHaveBeenCalledTimes(1));
    expect(mockApiPost).toHaveBeenCalledWith('/stress-test', {
      base: BASE_REQUEST,
      shock: {
        shocks: [
          {
            target: { scope: 'ticker', value: 'AAPL' },
            price_shock: -0.2,
            drift_shift: 0,
            vol_mult: 1,
          },
        ],
        shock_path: 'instant',
        corr_blend: 0,
        corr_overrides: [],
      },
    });
  });

  it('scopes a shock to a sector and supports instant timing', async () => {
    render(<ManualShockForm baseRequest={BASE_REQUEST} />);

    fireEvent.change(screen.getByLabelText('Shock target scope'), { target: { value: 'sector' } });
    fireEvent.change(screen.getByLabelText('Target sector'), { target: { value: 'Technology' } });
    fireEvent.change(screen.getByLabelText('Shock timing'), { target: { value: 'instant' } });
    fireEvent.submit(screen.getByRole('form', { name: 'Manual shock' }));

    await waitFor(() => expect(mockApiPost).toHaveBeenCalledTimes(1));
    expect(mockApiPost).toHaveBeenCalledWith('/stress-test', {
      base: BASE_REQUEST,
      shock: {
        shocks: [
          {
            target: { scope: 'sector', value: 'Technology' },
            price_shock: -0.2,
            drift_shift: 0,
            vol_mult: 1,
          },
        ],
        shock_path: 'instant',
        corr_blend: 0,
        corr_overrides: [],
      },
    });
  });

  it('rejects a ticker-scoped shock without a target value', async () => {
    render(<ManualShockForm baseRequest={BASE_REQUEST} />);

    fireEvent.change(screen.getByLabelText('Shock target scope'), { target: { value: 'ticker' } });
    fireEvent.submit(screen.getByRole('form', { name: 'Manual shock' }));

    expect(await screen.findByRole('alert')).toHaveTextContent('Target ticker requires a value');
    expect(mockApiPost).not.toHaveBeenCalled();
  });
});
