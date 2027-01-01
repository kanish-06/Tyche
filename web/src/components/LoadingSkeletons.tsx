'use client';

interface SkeletonProps {
  className?: string;
}

function SkeletonBlock({ className = '' }: SkeletonProps) {
  return <div className={`tyche-skeleton ${className}`} aria-hidden="true" />;
}

interface SkeletonContainerProps {
  className?: string;
}

/** Skeleton shown while POST /portfolio/fetch-data is in flight. */
export function PortfolioFetchSkeleton({ className = '' }: SkeletonContainerProps) {
  return (
    <section
      role="status"
      aria-label="Loading market data"
      aria-busy="true"
      data-testid="portfolio-fetch-skeleton"
      className={`tyche-card tyche-skeleton-panel ${className}`}
    >
      <SkeletonBlock className="tyche-skeleton-line tyche-skeleton-w-40" />
      <div className="tyche-skeleton-rows">
        {[0, 1, 2, 3].map(i => (
          <div key={i} className="tyche-skeleton-row">
            <SkeletonBlock className="tyche-skeleton-line tyche-skeleton-w-20" />
            <SkeletonBlock className="tyche-skeleton-line tyche-skeleton-w-60" />
          </div>
        ))}
      </div>
    </section>
  );
}

/** Skeleton shown while POST /simulate is in flight. */
export function SimulationSkeleton({ className = '' }: SkeletonContainerProps) {
  return (
    <section
      role="status"
      aria-label="Loading simulation results"
      aria-busy="true"
      data-testid="simulation-skeleton"
      className={`tyche-card tyche-skeleton-panel ${className}`}
    >
      <div className="tyche-skeleton-header">
        <SkeletonBlock className="tyche-skeleton-line tyche-skeleton-w-30" />
        <SkeletonBlock className="tyche-skeleton-pill" />
      </div>

      <div className="tyche-metric-grid">
        {Array.from({ length: 6 }, (_, i) => (
          <div key={i} className="tyche-skeleton-card">
            <SkeletonBlock className="tyche-skeleton-line tyche-skeleton-w-50" />
            <SkeletonBlock className="tyche-skeleton-line tyche-skeleton-value" />
          </div>
        ))}
      </div>

      <div className="tyche-chart-grid">
        {[0, 1].map(i => (
          <SkeletonBlock key={i} className="tyche-skeleton-chart" />
        ))}
      </div>

      <SkeletonBlock className="tyche-skeleton-telemetry" />
    </section>
  );
}

/** Skeleton shown while POST /stress-test is in flight. */
export function StressSkeleton({ className = '' }: SkeletonContainerProps) {
  return (
    <section
      role="status"
      aria-label="Loading stress test results"
      aria-busy="true"
      data-testid="stress-skeleton"
      className={`tyche-card tyche-skeleton-panel ${className}`}
    >
      <SkeletonBlock className="tyche-skeleton-line tyche-skeleton-w-40" />
      <div className="tyche-card-grid">
        {Array.from({ length: 6 }, (_, i) => (
          <div key={i} className="tyche-skeleton-card">
            <SkeletonBlock className="tyche-skeleton-line tyche-skeleton-w-40" />
            <SkeletonBlock className="tyche-skeleton-line tyche-skeleton-value" />
          </div>
        ))}
      </div>
      <SkeletonBlock className="tyche-skeleton-telemetry" />
    </section>
  );
}
