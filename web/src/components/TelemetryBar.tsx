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
    telemetry.device === 'gpu'
      ? 'bg-verdigris text-white border-verdigris'
      : 'bg-bronze text-white border-bronze';
  const sourceLabel = DATA_SOURCE_LABELS[dataSource];

  return (
    <section
      aria-label="Run telemetry"
      data-testid="telemetry-bar"
      className={`tyche-telemetry flex flex-wrap items-center gap-x-4 gap-y-2 bg-bg/50 border border-line rounded-lg px-3 py-2 text-xs text-muted ${className}`}
    >
      <span className="flex items-center gap-2">
        <span
          data-testid="telemetry-device-badge"
          data-device={telemetry.device}
          className={`inline-flex items-center rounded border px-2 py-0.5 font-body text-xs font-semibold tabular-nums ${deviceBadgeClass}`}
        >
          {deviceLabel}
        </span>
        <span className="text-muted">{telemetry.device_name}</span>
      </span>

      <span>
        Runtime:{' '}
        <span data-testid="telemetry-runtime" className="font-body tabular-nums text-ink">
          {formatNumber(telemetry.elapsed_ms)} ms
        </span>
      </span>

      <span>
        Throughput:{' '}
        <span data-testid="telemetry-throughput" className="font-body tabular-nums text-ink">
          {formatNumber(telemetry.paths_per_sec)} paths/s
        </span>
      </span>

      <span>
        Peak VRAM:{' '}
        <span data-testid="telemetry-vram" className="font-body tabular-nums text-ink">
          {formatNumber(telemetry.peak_vram_mb)} MiB
        </span>
      </span>

      <span className="ml-auto flex items-center gap-1">
        Data source:{' '}
        <span
          data-testid="telemetry-source"
          data-source={dataSource}
          className="inline-flex items-center rounded bg-line/40 px-2 py-0.5 font-body text-xs text-ink"
        >
          {sourceLabel}
        </span>
      </span>
    </section>
  );
}
