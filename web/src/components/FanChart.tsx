'use client';

import { useEffect, useRef, useMemo } from 'react';
import * as echarts from 'echarts';
import type { components } from '@/lib/api-types';
type FanResponse = components['schemas']['FanResponse'];

interface FanChartProps {
  fan: FanResponse;
  initialValue: number;
  yAxisRange?: [number, number];
  title?: string;
  className?: string;
}

const GILT_COLOR = '#8A6A12';

function getCSSVar(name: string): string {
  if (typeof window === 'undefined') return '';
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function prefersReducedMotion(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return false;
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

export default function FanChart({ fan, initialValue: _initialValue, yAxisRange, title, className }: FanChartProps) {
  const chartRef = useRef<HTMLDivElement>(null);
  const chartInstanceRef = useRef<echarts.ECharts | null>(null);

  const option = useMemo(() => {
    const days = fan.days;

    // Build paired bands for proper fill (p5-p95, p10-p90, p25-p75)
    const pairedBands = [
      { lower: 'p5', upper: 'p95', opacity: 0.06 },
      { lower: 'p10', upper: 'p90', opacity: 0.09 },
      { lower: 'p25', upper: 'p75', opacity: 0.14 },
    ];

    const pairedSeries = pairedBands.map((pair, idx) => ({
      name: `${pair.upper}-${pair.lower}`,
      type: 'line',
      data: fan[pair.upper as keyof FanResponse] as number[],
      smooth: true,
      showSymbol: false,
      lineStyle: { width: 0 },
      areaStyle: {
        color: {
          type: 'linear',
          x: 0, y: 0, x2: 0, y2: 1,
          colorStops: [
            { offset: 0, color: `${GILT_COLOR}00` },
            { offset: 1, color: `${GILT_COLOR}${Math.round(pair.opacity * 255).toString(16).padStart(2, '0')}` },
          ],
        },
        opacity: pair.opacity,
      },
      stack: 'quantiles',
      z: 3 - idx * 0.5,
    }));

    // Lower boundary series (invisible, just for stacking)
    const lowerBoundarySeries = pairedBands.map((pair, idx) => ({
      name: `${pair.lower}-boundary`,
      type: 'line',
      data: fan[pair.lower as keyof FanResponse] as number[],
      smooth: true,
      showSymbol: false,
      lineStyle: { width: 0 },
      areaStyle: { color: 'transparent' },
      stack: 'quantiles',
      z: 2 - idx * 0.5,
    }));

    // Median line on top
    const medianSeries = {
      name: 'Median (P50)',
      type: 'line',
      data: fan.p50,
      smooth: true,
      showSymbol: false,
      lineStyle: {
        color: GILT_COLOR,
        width: 3,
      },
      z: 20,
    };

    // Sample paths (up to 50, semi-transparent)
    const samplePathsSeries = (fan.sample_paths || []).slice(0, 50).map((path, i) => ({
      name: `Path ${i + 1}`,
      type: 'line',
      data: path,
      smooth: true,
      showSymbol: false,
      lineStyle: {
        color: `${GILT_COLOR}33`,
        width: 0.8,
      },
      z: 1,
      animation: false,
    }));

    return {
      title: title ? { text: title, left: 'center', top: 8, textStyle: { fontFamily: 'GFS Didot, serif', fontSize: 16, fontWeight: 'normal', color: getCSSVar('--ink') || '#13233A' } } : undefined,
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'cross', label: { backgroundColor: '#13233A' } },
        valueFormatter: (value: number) => `$${value.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`,
        backgroundColor: 'rgba(248, 250, 251, 0.95)',
        borderColor: '#C3CCD6',
        borderWidth: 1,
        textStyle: { color: '#13233A' },
        extraCssText: 'box-shadow: 0 4px 12px rgba(0,0,0,0.1);',
      },
      legend: {
        data: ['Median (P50)', 'P25-P75', 'P10-P90', 'P5-P95'],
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
        type: 'category',
        data: days.map(d => d === 0 ? 'Today' : `Day ${d}`),
        boundaryGap: false,
        axisLine: { lineStyle: { color: getCSSVar('--line') || '#C3CCD6' } },
        axisTick: { show: false },
        axisLabel: {
          color: getCSSVar('--muted') || '#4F5F75',
          fontFamily: 'IBM Plex Sans, sans-serif',
          fontSize: 11,
          interval: Math.max(1, Math.floor(days.length / 10)),
          formatter: (value: string) => value === 'Today' ? 'Today' : value.replace('Day ', 'D'),
        },
        splitLine: { show: false },
      },
      yAxis: {
        type: 'value',
        min: yAxisRange ? yAxisRange[0] : undefined,
        max: yAxisRange ? yAxisRange[1] : undefined,
        axisLine: { lineStyle: { color: getCSSVar('--line') || '#C3CCD6' } },
        axisTick: { show: false },
        axisLabel: {
          color: getCSSVar('--muted') || '#4F5F75',
          fontFamily: 'IBM Plex Sans, sans-serif',
          fontSize: 11,
          formatter: (value: number) => `$${(value / 1000).toFixed(0)}k`,
        },
        splitLine: { lineStyle: { color: getCSSVar('--line') || '#C3CCD6', type: 'dashed', opacity: 0.4 } },
      },
      series: [
        ...lowerBoundarySeries,
        ...pairedSeries,
        medianSeries,
        ...samplePathsSeries,
      ],
      animation: !prefersReducedMotion(),
      animationDuration: 800,
      animationEasing: 'cubicOut' as const,
    };
  }, [fan, yAxisRange, title]);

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
      aria-label={title || 'Fan chart showing portfolio value quantiles over time'}
    />
  );
}