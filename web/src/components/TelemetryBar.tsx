'use client';

import type { components } from '@/lib/api-types';

type TelemetryResponse = components['schemas']['TelemetryResponse'];
type DataSource = components['schemas']['SimulateResponse']['data_source'];

interface TelemetryBarProps {
  telemetry: TelemetryResponse;
  dataSource: DataSource;
  className?: string;
}

const DATA_SOURCE_LABELS: Record<DataSource, string> = {
  live: 'Live',
  cache: 'Cache',
  stale_cache: 'Stale cache',
  synthetic: 'Synthetic',
};

function formatNumber(value: number): string {
  return value.toLocaleString('en-US', { maximumFractionDigits: 2 });
}

export default function TelemetryBar({
  telemetry,
  dataSource,
  className = '',
}: TelemetryBarProps) {
  const deviceLabel = telemetry.device === 'gpu' ? 'GPU' : 'CPU';
  const deviceBadgeClass =
    telemetry.device === 'gpu' ? 'bg-verdigris tyche-badge-gpu' : 'bg-bronze tyche-badge-cpu';
  const sourceLabel = DATA_SOURCE_LABELS[dataSource];

  return (
    <section
      aria-label="Run telemetry"
      data-testid="telemetry-bar"
      className={`tyche-telemetry ${className}`}
    >
      <span className="tyche-telemetry-group">
        <span
          data-testid="telemetry-device-badge"
          data-device={telemetry.device}
          className={`tyche-badge tabular-nums ${deviceBadgeClass}`}
        >
          {deviceLabel}
        </span>
        <span>{telemetry.device_name}</span>
      </span>

      <span>
        Runtime:{' '}
        <span data-testid="telemetry-runtime" className="tyche-telemetry-value">
          {formatNumber(telemetry.elapsed_ms)} ms
        </span>
      </span>

      <span>
        Throughput:{' '}
        <span data-testid="telemetry-throughput" className="tyche-telemetry-value">
          {formatNumber(telemetry.paths_per_sec)} paths/s
        </span>
      </span>

      <span>
        Peak VRAM:{' '}
        <span data-testid="telemetry-vram" className="tyche-telemetry-value">
          {formatNumber(telemetry.peak_vram_mb)} MiB
        </span>
      </span>

      <span className="tyche-telemetry-source">
        Data source:{' '}
        <span
          data-testid="telemetry-source"
          data-source={dataSource}
          className="tyche-badge tyche-badge-source"
        >
          {sourceLabel}
        </span>
      </span>
    </section>
  );
}
