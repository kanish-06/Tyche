import '@testing-library/jest-dom';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import ErrorBanner from './ErrorBanner';

describe('ErrorBanner', () => {
  beforeEach(() => {
    cleanup();
  });

  it('renders a typed envelope with its code, server detail, and retry guidance', () => {
    render(
      <ErrorBanner
        error={{
          status: 422,
          body: { error: { code: 'WORK_LIMIT', message: 'Paths × horizon exceeds cap' } },
        }}
      />
    );

    const banner = screen.getByRole('alert');
    expect(banner).toHaveAttribute('data-error-code', 'WORK_LIMIT');
    expect(banner).toHaveTextContent('Simulation too large');
    expect(banner).toHaveTextContent('Paths × horizon exceeds cap');
    expect(banner).toHaveTextContent(/reduce the number of paths/i);
  });

  it('maps network failures and calls onRetry when clicked', () => {
    const onRetry = jest.fn();
    render(<ErrorBanner error={new TypeError('Failed to fetch')} onRetry={onRetry} />);

    const banner = screen.getByRole('alert');
    expect(banner).toHaveAttribute('data-error-code', 'NETWORK');
    expect(banner).toHaveTextContent(/could not reach the tyche api/i);

    fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it.each([
    ['VALIDATION', 'Invalid request'],
    ['DATA_UNAVAILABLE', 'Market data unavailable'],
    ['WORK_LIMIT', 'Simulation too large'],
    ['GPU_BUSY', 'GPU busy'],
    ['OUT_OF_MEMORY', 'Out of memory'],
  ])('renders the %s title', (code, title) => {
    render(<ErrorBanner error={{ code, message: 'detail' }} />);
    expect(screen.getByText(title)).toBeInTheDocument();
  });
});
