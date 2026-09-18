/**
 * Time Series Plot Component (ECharts)
 * Feature: 001-responsive-dataset-view
 * User Story 3: Advanced Zoom and Pan Controls
 * Implements: T050 - ECharts-based plotting with advanced zoom/pan
 */

'use client';

import { useMemo, memo } from 'react';
import ReactECharts from 'echarts-for-react';
import type { EChartsOption } from 'echarts';
import { useEChartsZoom } from '@/hooks/useEChartsZoom';

interface TimeSeriesPlotProps {
  data: Array<Array<number | null>>;
  labels: string[];
  selectedPlotColumns: string[];
}

interface SeriesData {
  name: string;
  data: Array<[number, number | null]>;
  color: string;
}

function TimeSeriesPlot({
  data,
  labels,
  selectedPlotColumns
}: TimeSeriesPlotProps) {
  const {
    getDataZoomConfig,
    getToolboxConfig,
    onDataZoom,
  } = useEChartsZoom();

  // Color palette for different series
  const colors = [
    '#8884d8', '#82ca9d', '#ffc658', '#ff7c7c', '#8dd1e1',
    '#d084d0', '#87d068', '#ffb347', '#ff6b6b', '#4ecdc4',
    '#a29bfe', '#fd79a8', '#fdcb6e', '#6c5ce7', '#00b894'
  ];

  // Convert data to ECharts format
  const seriesData: SeriesData[] = useMemo(() => {
    if (!data.length || !labels.length) return [];

    const result: SeriesData[] = [];

    // Skip frame column (index 0), process data columns
    for (let i = 1; i < labels.length; i++) {
      const seriesName = labels[i];
      const seriesPoints: Array<[number, number | null]> = data.map(row => [
        row[0] as number || 0,
        row[i],
      ]);

      result.push({
        name: seriesName,
        data: seriesPoints,
        color: colors[(i - 1) % colors.length],
      });
    }

    return result;
  }, [data, labels]);

  // ECharts option configuration
  const option: EChartsOption = useMemo(() => {
    if (seriesData.length === 0) return {};

    return {
      grid: {
        left: '60px',
        right: '80px',
        bottom: '80px',
        top: '60px',
        containLabel: false,
      },
      tooltip: {
        trigger: 'axis',
        axisPointer: {
          type: 'cross',
          label: {
            backgroundColor: '#6a7985',
          },
        },
        formatter: (params: unknown) => {
          if (!Array.isArray(params)) return '';

          const frame = params[0]?.data?.[0];
          let result = `<strong>Frame: ${frame}</strong><br/>`;

          params.forEach((param: { data: [number, number | null]; color: string; seriesName: string }) => {
            const value = param.data[1];
            const formattedValue = value !== null && value !== undefined
              ? (typeof value === 'number' ? value.toFixed(4) : value)
              : 'null';

            result += `
              <div style="display: flex; align-items: center; gap: 8px;">
                <span style="display: inline-block; width: 10px; height: 10px; background-color: ${param.color}; border-radius: 50%;"></span>
                <span>${param.seriesName}: ${formattedValue}</span>
              </div>
            `;
          });

          return result;
        },
        backgroundColor: '#fff',
        borderColor: '#ccc',
        borderWidth: 1,
        textStyle: {
          fontSize: 12,
          color: '#333',
        },
        padding: 10,
      },
      legend: {
        data: seriesData.map(s => s.name),
        top: 10,
        left: 'center',
        textStyle: {
          fontSize: 12,
        },
      },
      xAxis: {
        type: 'value',
        name: 'Frame Number',
        nameLocation: 'middle',
        nameGap: 30,
        nameTextStyle: {
          fontSize: 12,
          fontWeight: 'bold',
        },
        axisLabel: {
          fontSize: 11,
        },
      },
      yAxis: {
        type: 'value',
        name: selectedPlotColumns.length === 1 ? selectedPlotColumns[0] : 'Value',
        nameLocation: 'middle',
        nameGap: 45,
        nameTextStyle: {
          fontSize: 12,
          fontWeight: 'bold',
        },
        axisLabel: {
          fontSize: 11,
          formatter: (value: number) => {
            if (Math.abs(value) >= 1000) {
              return value.toExponential(2);
            }
            return value.toFixed(2);
          },
        },
      },
      series: seriesData.map(series => ({
        name: series.name,
        type: 'line',
        data: series.data,
        smooth: false,
        symbol: 'none',
        sampling: data.length > 5000 ? 'lttb' : undefined, // Use sampling for large datasets
        lineStyle: {
          width: 2,
          color: series.color,
        },
        itemStyle: {
          color: series.color,
        },
        emphasis: {
          focus: 'series',
          lineStyle: {
            width: 3,
          },
        },
        connectNulls: false,
      })),
      dataZoom: getDataZoomConfig(),
      toolbox: getToolboxConfig(),
    };
  }, [seriesData, selectedPlotColumns, getDataZoomConfig, getToolboxConfig, data.length]);

  if (!data.length || labels.length < 2) {
    return (
      <div className="text-center text-gray-500 py-8">
        No data available for plotting
      </div>
    );
  }

  // Generate accessible description
  const ariaLabel = `Time series plot showing ${seriesData.map(s => s.name).join(', ')} over ${data.length} frames`;

  return (
    <div
      className="w-full h-80"
      role="img"
      aria-label={ariaLabel}
      aria-live="polite"
      tabIndex={0}
    >
      <ReactECharts
        option={option}
        style={{ width: '100%', height: '100%' }}
        opts={{ renderer: 'canvas' }}
        onEvents={{
          dataZoom: onDataZoom,
        }}
        notMerge={true}
        lazyUpdate={true}
      />
    </div>
  );
}

// Memoize the component to prevent re-renders when parent re-renders
// Use a custom comparison function to only re-render when data, labels, or selectedPlotColumns change
const MemoizedTimeSeriesPlot = memo(TimeSeriesPlot, (prevProps, nextProps) => {
  return (
    prevProps.data === nextProps.data &&
    prevProps.labels === nextProps.labels &&
    JSON.stringify(prevProps.selectedPlotColumns) === JSON.stringify(nextProps.selectedPlotColumns)
  );
});

MemoizedTimeSeriesPlot.displayName = 'TimeSeriesPlot';

export default MemoizedTimeSeriesPlot;
