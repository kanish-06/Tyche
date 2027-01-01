'use client';

import { useEffect, useRef, useMemo } from 'react';
import * as echarts from 'echarts';
import type { components } from '@/lib/api-types';
type HistogramResponse = components['schemas']['HistogramResponse'];
type MetricsResponse = components['schemas']['MetricsResponse'];

interface LossHistogramProps {
  histogram: HistogramResponse;
  metrics: Pick<MetricsResponse, 'var_95' | 'var_99' | 'cvar_95' | 'cvar_99'>;
  initialValue: number;
  title?: string;
  className?: string;
}

const TYRIAN_COLOR = '#7B2D5C';
const VERDIGRIS_COLOR = '#2C7265';
const VERDIGRIS_LIGHT = '#63B5A3';

function getCSSVar(name: string): string {
  if (typeof window === 'undefined') return '';
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function prefersReducedMotion(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return false;
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

export default function LossHistogram({ histogram, metrics, initialValue, title, className }: LossHistogramProps) {
  const chartRef = useRef<HTMLDivElement>(null);
  const chartInstanceRef = useRef<echarts.ECharts | null>(null);

  const option = useMemo(() => {
    const edges = histogram.edges;
    const counts = histogram.counts;

    if (!edges.length || !counts.length || edges.length !== counts.length + 1) {
      return {};
    }

    // Bin centers for bar chart
    const binCenters = edges.slice(0, -1).map((edge, i) => (edge + edges[i + 1]) / 2);

    // Convert loss to return for display (negative loss = positive return)
    const data = counts.map((count, i) => ({
      value: count,
      binCenter: binCenters[i],
      binStart: edges[i],
      binEnd: edges[i + 1],
      returnPct: -binCenters[i] / initialValue,
    }));

    const maxCount = Math.max(...counts);

    // Mark line positions
    const var95 = metrics.var_95 ?? 0;
    const var99 = metrics.var_99 ?? 0;
    const cvar95 = metrics.cvar_95 ?? 0;
    const cvar99 = metrics.cvar_99 ?? 0;

    const markLines = [
      {
        name: 'VaR 95%',
        xAxis: var95,
        lineStyle: { color: TYRIAN_COLOR, width: 2, type: 'solid' },
        label: {
          show: true,
          position: 'start',
          formatter: `VaR 95%: \$${var95.toLocaleString(undefined, { minimumFractionDigits: 0 })}`,
          color: TYRIAN_COLOR,
          fontWeight: 'bold',
          fontFamily: 'IBM Plex Sans, sans-serif',
          fontSize: 11,
          backgroundColor: 'rgba(255,255,255,0.9)',
          padding: [4, 8],
          borderRadius: 4,
        },
        symbol: 'none',
      },
      {
        name: 'VaR 99%',
        xAxis: var99,
        lineStyle: { color: TYRIAN_COLOR, width: 2, type: 'dashed' },
        label: {
          show: true,
          position: 'start',
          formatter: `VaR 99%: \$${var99.toLocaleString(undefined, { minimumFractionDigits: 0 })}`,
          color: TYRIAN_COLOR,
          fontWeight: 'bold',
          fontFamily: 'IBM Plex Sans, sans-serif',
          fontSize: 11,
          backgroundColor: 'rgba(255,255,255,0.9)',
          padding: [4, 8],
          borderRadius: 4,
        },
        symbol: 'none',
      },
      {
        name: 'CVaR 95%',
        xAxis: cvar95,
        lineStyle: { color: VERDIGRIS_COLOR, width: 2, type: 'solid' },
        label: {
          show: true,
          position: 'end',
          formatter: `CVaR 95%: \$${cvar95.toLocaleString(undefined, { minimumFractionDigits: 0 })}`,
          color: VERDIGRIS_COLOR,
          fontWeight: 'bold',
          fontFamily: 'IBM Plex Sans, sans-serif',
          fontSize: 11,
          backgroundColor: 'rgba(255,255,255,0.9)',
          padding: [4, 8],
          borderRadius: 4,
        },
        symbol: 'none',
      },
      {
        name: 'CVaR 99%',
        xAxis: cvar99,
        lineStyle: { color: VERDIGRIS_COLOR, width: 2, type: 'dashed' },
        label: {
          show: true,
          position: 'end',
          formatter: `CVaR 99%: \$${cvar99.toLocaleString(undefined, { minimumFractionDigits: 0 })}`,
          color: VERDIGRIS_COLOR,
          fontWeight: 'bold',
          fontFamily: 'IBM Plex Sans, sans-serif',
          fontSize: 11,
          backgroundColor: 'rgba(255,255,255,0.9)',
          padding: [4, 8],
          borderRadius: 4,
        },
        symbol: 'none',
      },
    ];

    // Shaded regions for tail areas (unused, could be added to series as markArea)
    // const markAreas = [
    //   {
    //     name: 'VaR 95%–99%',
    //     itemStyle: { color: `${TYRIAN_COLOR}1A` },
    //     silent: true,
    //     data: [[{ xAxis: var95 }, { xAxis: var99 }]],
    //   },
    //   {
    //     name: 'Beyond VaR 99%',
    //     itemStyle: { color: `${TYRIAN_COLOR}33` },
    //     silent: true,
    //     data: [[{ xAxis: var99 }, { xAxis: 'max' }]],
    //   },
    // ];

    return {
      title: title ? { text: title, left: 'center', top: 8, textStyle: { fontFamily: 'GFS Didot, serif', fontSize: 16, fontWeight: 'normal', color: getCSSVar('--ink') || '#13233A' } } : undefined,
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        formatter: (params: any) => {
          const p = Array.isArray(params) ? params[0] : params;
          if (!p.data) return '';
          const d = p.data as typeof data[0];
          return `
            <div style="font-family: 'IBM Plex Sans', sans-serif;">
              <div style="font-weight: 600; margin-bottom: 4px;">Loss Range</div>
              <div>\$${d.binStart.toLocaleString(undefined, { maximumFractionDigits: 0 })} – \$${d.binEnd.toLocaleString(undefined, { maximumFractionDigits: 0 })}</div>
              <div style="margin-top: 4px;">Return: ${(d.returnPct * 100).toFixed(2)}%</div>
              <div>Paths: ${d.value.toLocaleString()}</div>
            </div>
          `;
        },
        backgroundColor: 'rgba(248, 250, 251, 0.95)',
        borderColor: '#C3CCD6',
        borderWidth: 1,
        textStyle: { color: '#13233A' },
        extraCssText: 'box-shadow: 0 4px 12px rgba(0,0,0,0.1);',
      },
      legend: {
        data: ['Loss Distribution', 'VaR 95%–99%', 'Beyond VaR 99%', 'VaR 95%', 'VaR 99%', 'CVaR 95%', 'CVaR 99%'],
        bottom: 0,
        textStyle: { color: getCSSVar('--muted') || '#4F5F75', fontFamily: 'IBM Plex Sans, sans-serif', fontSize: 11 },
        selectedMode: false,
      },
      grid: {
        left: 56,
        right: 24,
        top: title ? 44 : 24,
        bottom: 40,
        containLabel: true,
      },
      xAxis: {
        type: 'value',
        name: 'Loss ($)',
        nameLocation: 'center',
        nameGap: 28,
        nameTextStyle: { color: getCSSVar('--muted') || '#4F5F75', fontFamily: 'IBM Plex Sans, sans-serif', fontSize: 11 },
        axisLine: { lineStyle: { color: getCSSVar('--line') || '#C3CCD6' } },
        axisTick: { show: false },
        axisLabel: {
          color: getCSSVar('--muted') || '#4F5F75',
          fontFamily: 'IBM Plex Sans, sans-serif',
          fontSize: 11,
          formatter: (value: number) => `$${(value / 1000).toFixed(0)}k`,
        },
        splitLine: { show: false },
        min: 0,
      },
      yAxis: {
        type: 'value',
        name: 'Paths',
        nameLocation: 'center',
        nameGap: 36,
        nameTextStyle: { color: getCSSVar('--muted') || '#4F5F75', fontFamily: 'IBM Plex Sans, sans-serif', fontSize: 11 },
        axisLine: { lineStyle: { color: getCSSVar('--line') || '#C3CCD6' } },
        axisTick: { show: false },
        axisLabel: {
          color: getCSSVar('--muted') || '#4F5F75',
          fontFamily: 'IBM Plex Sans, sans-serif',
          fontSize: 11,
          formatter: (value: number) => value >= 1000 ? `${(value / 1000).toFixed(0)}k` : value.toString(),
        },
        splitLine: { lineStyle: { color: getCSSVar('--line') || '#C3CCD6', type: 'dashed', opacity: 0.4 } },
        min: 0,
        max: maxCount * 1.15,
      },
      series: [
        {
          name: 'Loss Distribution',
          type: 'bar',
          data: data.map(d => d.value),
          barWidth: '90%',
          itemStyle: {
            // eslint-disable-next-line @typescript-eslint/no-explicit-any
            color: (params: any) => {
              const binStart = edges[params.dataIndex];
              const binEnd = edges[params.dataIndex + 1];
              const binCenter = (binStart + binEnd) / 2;

              if (binCenter >= var99) return { color: `${TYRIAN_COLOR}66` };
              if (binCenter >= var95) return { color: `${TYRIAN_COLOR}33` };
              return { color: `${VERDIGRIS_COLOR}66` };
            },
          },
          emphasis: { itemStyle: { color: VERDIGRIS_LIGHT } },
          z: 2,
        },
        ...markLines.map(ml => ({
          name: ml.name,
          type: 'line',
          markLine: {
            silent: false,
            data: [ml],
            animation: false,
          },
        })),
      ],
      animation: !prefersReducedMotion(),
      animationDuration: 800,
      animationEasing: 'cubicOut' as const,
    };
  }, [histogram, metrics, initialValue, title]);

  useEffect(() => {
    if (!chartRef.current) return;

    const instance = echarts.init(chartRef.current);
    chartInstanceRef.current = instance;
    instance.setOption(option, true);

    const handleResize = () => instance.resize();
    window.addEventListener('resize', handleResize);
    const resizeObserver =
      typeof ResizeObserver !== 'undefined' ? new ResizeObserver(handleResize) : null;
    resizeObserver?.observe(chartRef.current);

    return () => {
      window.removeEventListener('resize', handleResize);
      resizeObserver?.disconnect();
      instance.dispose();
      chartInstanceRef.current = null;
    };
  }, [option]);

  useEffect(() => {
    if (chartInstanceRef.current) {
      chartInstanceRef.current.setOption(option, true);
    }
  }, [option]);

  return (
    <div
      ref={chartRef}
      className={`tyche-chart w-full h-[480px] bg-surface border border-line rounded-lg ${className || ''}`}
      role="img"
      aria-label={title || 'Loss histogram with VaR and CVaR markers'}
    />
  );
}