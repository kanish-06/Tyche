import '@testing-library/jest-dom';
import { render, screen, cleanup } from '@testing-library/react';
import TelemetryBar from './TelemetryBar';
import type { components } from '@/lib/api-types';

type TelemetryResponse = components['schemas']['TelemetryResponse'];
type DataSource = components['schemas']['SimulateResponse']['data_source'];

const BASE_TELEMETRY: TelemetryResponse = {
  device: 'gpu',
  device_name: 'NVIDIA RTX 4090',
  elapsed_ms: 123.4,
  paths_per_sec: 1200000,
  peak_vram_mb: 512.5,
  chunk_size: 1000000,
  n_chunks: 1,
  precision: 'float32',
  seed: 42,
  clipped_returns: 0,
};

function makeTelemetry(overrides: Partial<TelemetryResponse> = {}): TelemetryResponse {
  return { ...BASE_TELEMETRY, ...overrides };
}

describe('TelemetryBar', () => {
  beforeEach(() => {
    cleanup();
  });

  it('renders GPU badge, runtime, throughput, VRAM, and live source', () => {
    render(
      <TelemetryBar
        telemetry={makeTelemetry()}
        dataSource="live"
      />
    );

    const badge = screen.getByTestId('telemetry-device-badge');
    expect(badge).toHaveTextContent('GPU');
    expect(badge).toHaveAttribute('data-device', 'gpu');
    expect(badge.className).toContain('bg-verdigris');
    expect(screen.getByText('NVIDIA RTX 4090')).toBeInTheDocument();

    expect(screen.getByTestId('telemetry-runtime')).toHaveTextContent('123.4 ms');
    expect(screen.getByTestId('telemetry-throughput')).toHaveTextContent('1,200,000 paths/s');
    expect(screen.getByTestId('telemetry-vram')).toHaveTextContent('512.5 MiB');

    const source = screen.getByTestId('telemetry-source');
    expect(source).toHaveTextContent('Live');
    expect(source).toHaveAttribute('data-source', 'live');
  });

  it('renders CPU badge and stale cache source', () => {
    render(
      <TelemetryBar
        telemetry={makeTelemetry({
          device: 'cpu',
          device_name: 'Test CPU',
          elapsed_ms: 12,
          paths_per_sec: 25000,
          peak_vram_mb: 0,
        })}
        dataSource="stale_cache"
      />
    );

    const badge = screen.getByTestId('telemetry-device-badge');
    expect(badge).toHaveTextContent('CPU');
    expect(badge).toHaveAttribute('data-device', 'cpu');
    expect(badge.className).toContain('bg-bronze');

    expect(screen.getByTestId('telemetry-runtime')).toHaveTextContent('12 ms');
    expect(screen.getByTestId('telemetry-throughput')).toHaveTextContent('25,000 paths/s');
    expect(screen.getByTestId('telemetry-vram')).toHaveTextContent('0 MiB');

    const source = screen.getByTestId('telemetry-source');
    expect(source).toHaveTextContent('Stale cache');
    expect(source).toHaveAttribute('data-source', 'stale_cache');
  });

  it.each<[DataSource, string]>([
    ['cache', 'Cache'],
    ['stale_cache', 'Stale cache'],
    ['live', 'Live'],
    ['synthetic', 'Synthetic'],
  ])('renders the %s data source label', (dataSource, label) => {
    render(<TelemetryBar telemetry={makeTelemetry()} dataSource={dataSource} />);

    const source = screen.getByTestId('telemetry-source');
    expect(source).toHaveTextContent(label);
    expect(source).toHaveAttribute('data-source', dataSource);
  });
});
