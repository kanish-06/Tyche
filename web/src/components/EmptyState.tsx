'use client';

interface EmptyStateProps {
  onLoadSample: () => void;
  className?: string;
}

/** Empty results state shown before any simulation has run. */
export default function EmptyState({ onLoadSample, className = '' }: EmptyStateProps) {
  return (
    <div
      data-testid="empty-state"
      className={`tyche-card tyche-empty-state ${className}`}
    >
      <h3 className="font-display tyche-empty-title">No simulation yet</h3>
      <p className="tyche-empty-copy">
        Add tickers and run your first simulation, or start from a ready-to-run
        4-asset sample portfolio weighted to exactly 100%.
      </p>
      <button
        type="button"
        onClick={onLoadSample}
        className="tyche-btn tyche-btn-primary"
      >
        Load sample portfolio
      </button>
      <ul className="tyche-empty-list">
        <li>VaR / CVaR at 95% and 99%</li>
        <li>Max drawdown percentiles</li>
        <li>Probability of loss &amp; ruin</li>
        <li>Component CVaR breakdown</li>
      </ul>
    </div>
  );
}
