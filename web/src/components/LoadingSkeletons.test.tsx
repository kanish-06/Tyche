import '@testing-library/jest-dom';
import { cleanup, render, screen } from '@testing-library/react';
import {
  PortfolioFetchSkeleton,
  SimulationSkeleton,
  StressSkeleton,
} from './LoadingSkeletons';

describe('LoadingSkeletons', () => {
  beforeEach(() => {
    cleanup();
  });

  it.each<[string, React.ReactElement, string]>([
    ['portfolio fetch', <PortfolioFetchSkeleton key="fetch" />, 'portfolio-fetch-skeleton'],
    ['simulation', <SimulationSkeleton key="sim" />, 'simulation-skeleton'],
    ['stress test', <StressSkeleton key="stress" />, 'stress-skeleton'],
  ])('renders the %s skeleton with status semantics', (_name, element, testId) => {
    render(element);
    const status = screen.getByTestId(testId);
    expect(status).toHaveAttribute('role', 'status');
    expect(status).toHaveAttribute('aria-busy', 'true');
  });

  it('renders a simulation skeleton with metric and chart placeholders', () => {
    const { container } = render(<SimulationSkeleton />);
    expect(container.querySelectorAll('.tyche-skeleton-card').length).toBe(6);
    expect(container.querySelectorAll('.tyche-skeleton-chart').length).toBe(2);
  });
});
