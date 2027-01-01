import '@testing-library/jest-dom';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import PortfolioBuilder from './PortfolioBuilder';
import { apiPost } from '@/lib/api-client';

jest.mock('echarts', () => ({
  init: jest.fn(() => ({
    setOption: jest.fn(),
    resize: jest.fn(),
    dispose: jest.fn(),
  })),
}));

jest.mock('@/lib/api-client', () => ({
  apiPost: jest.fn(),
}));

const mockApiPost = apiPost as jest.MockedFunction<typeof apiPost>;

function readWeights(): number[] {
  return screen
    .getAllByLabelText(/^Weight for /)
    .map(input => parseFloat((input as HTMLInputElement).value));
}

describe('PortfolioBuilder empty and loading states', () => {
  beforeEach(() => {
    cleanup();
    jest.clearAllMocks();
  });

  it('shows the empty state and loads a valid 4-asset 100% sample portfolio', () => {
    render(<PortfolioBuilder />);

    expect(screen.getByTestId('empty-state')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Load sample portfolio' })).toBeInTheDocument();

    // Diverge from the sample first so the button visibly populates it.
    const tickerInputs = screen.getAllByLabelText('Ticker') as HTMLInputElement[];
    fireEvent.change(tickerInputs[0], { target: { value: 'TSLA' } });
    const weightInputs = screen.getAllByLabelText(/^Weight for /) as HTMLInputElement[];
    fireEvent.change(weightInputs[0], { target: { value: '10' } });

    fireEvent.click(screen.getByRole('button', { name: 'Load sample portfolio' }));

    const restoredTickers = (screen.getAllByLabelText('Ticker') as HTMLInputElement[]).map(
      input => input.value
    );
    expect(restoredTickers).toEqual(['AAPL', 'MSFT', 'TLT', 'GLD']);
    expect(restoredTickers).toHaveLength(4);

    const weights = readWeights();
    expect(weights).toHaveLength(4);
    expect(weights.reduce((sum, weight) => sum + weight, 0)).toBeCloseTo(100, 6);

    // The form is immediately runnable (no validation errors).
    expect(screen.getByText('Ready to simulate')).toBeInTheDocument();
  });

  it('shows a loading skeleton while /simulate is in flight', async () => {
    mockApiPost.mockImplementation(() => new Promise<never>(() => {}));
    render(<PortfolioBuilder />);

    const runButton = screen.getByRole('button', { name: 'Run Simulation' });
    const form = runButton.closest('form');
    expect(form).not.toBeNull();
    fireEvent.submit(form as HTMLFormElement);

    await waitFor(() => expect(mockApiPost).toHaveBeenCalledWith('/simulate', expect.anything()));
    expect(screen.getByTestId('simulation-skeleton')).toBeInTheDocument();
    expect(screen.queryByTestId('empty-state')).not.toBeInTheDocument();
  });
});
