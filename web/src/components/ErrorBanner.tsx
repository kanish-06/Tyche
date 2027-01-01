'use client';

import { mapApiError } from '@/lib/api-errors';

interface ErrorBannerProps {
  error: unknown;
  title?: string;
  onRetry?: () => void;
  retryLabel?: string;
  className?: string;
}

/** Inline error banner with typed API error code mapping and retry guidance. */
export default function ErrorBanner({
  error,
  title,
  onRetry,
  retryLabel = 'Try again',
  className = '',
}: ErrorBannerProps) {
  const guidance = mapApiError(error);
  const heading = title ?? guidance.title;
  const showDetail = guidance.detail && guidance.detail !== guidance.message;

  return (
    <div
      role="alert"
      data-testid="error-banner"
      data-error-code={guidance.code}
      className={`tyche-error-banner ${className}`}
    >
      <div className="tyche-error-content">
        <strong className="tyche-error-title">{heading}</strong>
        <p className="tyche-error-message">{guidance.message}</p>
        {showDetail && <p className="tyche-error-detail">{guidance.detail}</p>}
        <p className="tyche-error-guidance">{guidance.retryGuidance}</p>
      </div>
      {onRetry && (
        <button type="button" onClick={onRetry} className="tyche-btn tyche-btn-secondary">
          {retryLabel}
        </button>
      )}
    </div>
  );
}
