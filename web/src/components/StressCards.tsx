'use client';

import type { components } from '@/lib/api-types';

type StressTestResponse = components['schemas']['StressTestResponse'];

interface StressCardsProps {
  result: StressTestResponse;
  className?: string;
}

type MetricFormat = 'currency' | 'percent';

interface MetricRow {
  key: string;
  label: string;
  format: MetricFormat;
  higherIsWorse: boolean;
  baseline: number | null;
  stressed: number | null;
  delta: number | null;
}

function difference(stressed: number | null, baseline: number | null): number | null {
  if (stressed === null || baseline === null) return null;
  return stressed - baseline;
}

function formatCurrency(value: number | null): string {
  if (value === null) return '—';
  const absolute = Math.abs(value).toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  return value < 0 ? `-$${absolute}` : `$${absolute}`;
}

function formatPercent(value: number | null): string {
  if (value === null) return '—';
  return `${(value * 100).toFixed(2)}%`;
}

function formatCurrencyDelta(value: number | null): string {
  if (value === null) return '—';
  const absolute = Math.abs(value).toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (absolute === '0.00') return '$0.00';
  return `${value > 0 ? '+' : '-'}$${absolute}`;
}

function formatPercentDelta(value: number | null): string {
  if (value === null) return '—';
  const absolute = Math.abs(value * 100).toFixed(2);
  if (absolute === '0.00') return '0.00 pp';
  return `${value > 0 ? '+' : '-'}${absolute} pp`;
}

function formatValue(value: number | null, format: MetricFormat): string {
  return format === 'currency' ? formatCurrency(value) : formatPercent(value);
}

function formatDelta(value: number | null, format: MetricFormat): string {
  return format === 'currency'
    ? formatCurrencyDelta(value)
    : formatPercentDelta(value);
}

function deltaColorClass(row: MetricRow): string {
  if (row.delta === null) return 'text-muted';
  if (row.format === 'currency') {
    if (Math.abs(row.delta) < 0.005) return 'text-muted';
  } else if (Math.abs(row.delta * 100) < 0.005) {
    return 'text-muted';
  }
  const worse = row.delta > 0 === row.higherIsWorse;
  return worse ? 'text-tyrian' : 'text-verdigris';
}

function buildMetricRows(result: StressTestResponse): MetricRow[] {
  const baseline = result.baseline.metrics;
  const stressed = result.stressed.metrics;
  const deltas = result.deltas;

  return [
    {
      key: 'var_95',
      label: 'VaR 95%',
      format: 'currency',
      higherIsWorse: true,
      baseline: baseline.var_95,
      stressed: stressed.var_95,
      delta: deltas.var_95,
    },
    {
      key: 'var_99',
      label: 'VaR 99%',
      format: 'currency',
      higherIsWorse: true,
      baseline: baseline.var_99,
      stressed: stressed.var_99,
      delta: difference(stressed.var_99, baseline.var_99),
    },
    {
      key: 'cvar_95',
      label: 'CVaR 95%',
      format: 'currency',
      higherIsWorse: true,
      baseline: baseline.cvar_95,
      stressed: stressed.cvar_95,
      delta: deltas.cvar_95,
    },
    {
      key: 'cvar_99',
      label: 'CVaR 99%',
      format: 'currency',
      higherIsWorse: true,
      baseline: baseline.cvar_99,
      stressed: stressed.cvar_99,
      delta: difference(stressed.cvar_99, baseline.cvar_99),
    },
    {
      key: 'prob_loss',
      label: 'P(Loss)',
      format: 'percent',
      higherIsWorse: true,
      baseline: baseline.prob_loss,
      stressed: stressed.prob_loss,
      delta: deltas.prob_loss,
    },
    {
      key: 'p50',
      label: 'P50 (median terminal)',
      format: 'currency',
      higherIsWorse: false,
      baseline: baseline.p50,
      stressed: stressed.p50,
      delta: deltas.p50,
    },
    {
      key: 'p10',
      label: 'P10',
      format: 'currency',
      higherIsWorse: false,
      baseline: baseline.p10,
      stressed: stressed.p10,
      delta: difference(stressed.p10, baseline.p10),
    },
    {
      key: 'p90',
      label: 'P90',
      format: 'currency',
      higherIsWorse: false,
      baseline: baseline.p90,
      stressed: stressed.p90,
      delta: difference(stressed.p90, baseline.p90),
    },
    {
      key: 'mean_terminal',
      label: 'Mean terminal',
      format: 'currency',
      higherIsWorse: false,
      baseline: baseline.mean_terminal,
      stressed: stressed.mean_terminal,
      delta: difference(stressed.mean_terminal, baseline.mean_terminal),
    },
    {
      key: 'mdd_p95',
      label: 'MDD P95',
      format: 'percent',
      higherIsWorse: true,
      baseline: baseline.mdd_p95,
      stressed: stressed.mdd_p95,
      delta: difference(stressed.mdd_p95, baseline.mdd_p95),
    },
    {
      key: 'mdd_p99',
      label: 'MDD P99',
      format: 'percent',
      higherIsWorse: true,
      baseline: baseline.mdd_p99,
      stressed: stressed.mdd_p99,
      delta: difference(stressed.mdd_p99, baseline.mdd_p99),
    },
  ];
}

export default function StressCards({ result, className = '' }: StressCardsProps) {
  const rows = buildMetricRows(result);

  return (
    <section
      className={`tyche-card tyche-stress-cards bg-surface border border-line rounded-lg p-4 space-y-3 ${className}`}
      aria-label="Baseline versus stressed metrics"
      data-testid="stress-cards"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="font-display text-lg font-normal text-ink">Baseline vs stressed</h3>
        <div className="flex items-center gap-3 text-xs text-muted">
          <span className="flex items-center gap-1">
            <span className="inline-block w-3 border-t-2 border-verdigris" aria-hidden="true" />
            Baseline
          </span>
          <span className="flex items-center gap-1">
            <span className="inline-block w-3 border-t-2 border-dashed border-tyrian" aria-hidden="true" />
            Stressed
          </span>
        </div>
      </div>

      <div className="tyche-card-grid grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {rows.map(row => (
          <div
            key={row.key}
            data-testid={`stress-card-${row.key}`}
            className="tyche-stress-card bg-bg/50 border border-line rounded-lg p-3"
          >
            <h4 className="text-xs text-muted">{row.label}</h4>
            <dl className="tyche-stress-card-values mt-2 grid grid-cols-3 gap-2 text-sm">
              <div>
                <dt className="text-xs text-muted">Baseline</dt>
                <dd
                  data-testid={`stress-card-${row.key}-baseline`}
                  data-raw-value={row.baseline ?? ''}
                  className="font-body tabular-nums text-verdigris"
                >
                  {formatValue(row.baseline, row.format)}
                </dd>
              </div>
              <div>
                <dt className="text-xs text-muted">Stressed</dt>
                <dd
                  data-testid={`stress-card-${row.key}-stressed`}
                  data-raw-value={row.stressed ?? ''}
                  className="font-body tabular-nums text-tyrian"
                >
                  {formatValue(row.stressed, row.format)}
                </dd>
              </div>
              <div>
                <dt className="text-xs text-muted">Δ</dt>
                <dd
                  data-testid={`stress-card-${row.key}-delta`}
                  data-raw-delta={row.delta ?? ''}
                  className={`font-body tabular-nums font-semibold ${deltaColorClass(row)}`}
                >
                  {formatDelta(row.delta, row.format)}
                </dd>
              </div>
            </dl>
          </div>
        ))}
      </div>
    </section>
  );
}
