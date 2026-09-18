/**
 * Component tests for TimeSeriesPlot (ECharts version)
 * Feature: 001-responsive-dataset-view
 * User Story 3: Advanced Zoom and Pan Controls
 * Test Phase: RED - These tests should FAIL until ECharts implementation is complete
 */

import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import TimeSeriesPlot from '@/components/TimeSeriesPlot';

// Mock echarts-for-react
jest.mock('echarts-for-react', () => {
  return jest.fn().mockImplementation(({ option, onEvents, style }) => {
    return (
      <div
        data-testid="echarts-plot"
        data-option={JSON.stringify(option)}
        data-events={JSON.stringify(Object.keys(onEvents || {}))}
        style={style}
      >
        ECharts Plot Mock
      </div>
    );
  });
});

describe('TimeSeriesPlot (ECharts)', () => {
  const mockData = [
    [0, 1.5, 2.3],
    [1, 1.8, 2.1],
    [2, 2.0, 1.9],
    [3, 1.9, 2.2],
    [4, 2.1, 2.4],
  ];

  const mockLabels = ['Frame', 'joint_position_1', 'velocity_x'];
  const mockSelectedColumns = ['joint_position_1', 'velocity_x'];

  beforeEach(() => {
    jest.clearAllMocks();
  });

  describe('Basic Rendering', () => {
    it('should render ECharts plot with data', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      expect(chart).toBeInTheDocument();
    });

    it('should display empty state when no data provided', () => {
      render(
        <TimeSeriesPlot
          data={[]}
          labels={[]}
          selectedPlotColumns={[]}
        />
      );

      expect(screen.getByText(/no data available/i)).toBeInTheDocument();
    });

    it('should display empty state when labels are insufficient', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={['Frame']}
          selectedPlotColumns={[]}
        />
      );

      expect(screen.getByText(/no data available/i)).toBeInTheDocument();
    });

    it('should render with correct dimensions', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      expect(chart).toHaveStyle({ width: '100%', height: '100%' });
    });
  });

  describe('ECharts Configuration', () => {
    it('should configure ECharts with correct data series', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      // Should have series for each data column (excluding Frame)
      expect(option.series).toHaveLength(2);
      expect(option.series[0].name).toBe('joint_position_1');
      expect(option.series[1].name).toBe('velocity_x');
    });

    it('should configure tooltip with correct formatter', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      expect(option.tooltip).toBeDefined();
      expect(option.tooltip.trigger).toBe('axis');
    });

    it('should configure x-axis with frame numbers', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      expect(option.xAxis).toBeDefined();
      expect(option.xAxis.name).toBe('Frame Number');
      expect(option.xAxis.type).toBe('value');
    });

    it('should configure y-axis with appropriate label', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      expect(option.yAxis).toBeDefined();
      expect(option.yAxis.type).toBe('value');
    });

    it('should show single column name as y-axis label when only one column selected', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={['Frame', 'joint_position_1']}
          selectedPlotColumns={['joint_position_1']}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      expect(option.yAxis.name).toBe('joint_position_1');
    });

    it('should show "Value" as y-axis label when multiple columns selected', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      expect(option.yAxis.name).toBe('Value');
    });
  });

  describe('Zoom and Pan Features', () => {
    it('should enable dataZoom feature for mouse wheel zoom', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      expect(option.dataZoom).toBeDefined();
      expect(Array.isArray(option.dataZoom)).toBe(true);

      // Should have inside zoom (mouse wheel)
      const insideZoom = option.dataZoom.find((dz: any) => dz.type === 'inside');
      expect(insideZoom).toBeDefined();
      expect(insideZoom.zoomOnMouseWheel).toBe(true);
    });

    it('should enable slider zoom control', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      // Should have slider zoom
      const sliderZoom = option.dataZoom.find((dz: any) => dz.type === 'slider');
      expect(sliderZoom).toBeDefined();
    });

    it('should enable toolbox with zoom reset', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      expect(option.toolbox).toBeDefined();
      expect(option.toolbox.feature).toBeDefined();
      expect(option.toolbox.feature.dataZoom).toBeDefined();
      expect(option.toolbox.feature.restore).toBeDefined();
    });

    it('should configure touch gestures for mobile', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      const insideZoom = option.dataZoom.find((dz: any) => dz.type === 'inside');
      expect(insideZoom.zoomOnMouseWheel).toBe(true);
      expect(insideZoom.moveOnMouseMove).toBe(true);
    });
  });

  describe('Legend and Grid', () => {
    it('should display legend for multiple series', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      expect(option.legend).toBeDefined();
      expect(option.legend.data).toEqual(['joint_position_1', 'velocity_x']);
    });

    it('should configure grid with appropriate margins', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      expect(option.grid).toBeDefined();
      expect(option.grid.left).toBeDefined();
      expect(option.grid.right).toBeDefined();
      expect(option.grid.bottom).toBeDefined();
      expect(option.grid.top).toBeDefined();
    });
  });

  describe('Data Formatting', () => {
    it('should convert data array to ECharts format correctly', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      // First series should have correct data points
      expect(option.series[0].data).toEqual([
        [0, 1.5],
        [1, 1.8],
        [2, 2.0],
        [3, 1.9],
        [4, 2.1],
      ]);

      // Second series should have correct data points
      expect(option.series[1].data).toEqual([
        [0, 2.3],
        [1, 2.1],
        [2, 1.9],
        [3, 2.2],
        [4, 2.4],
      ]);
    });

    it('should handle null values in data', () => {
      const dataWithNulls = [
        [0, 1.5, null],
        [1, null, 2.1],
        [2, 2.0, 1.9],
      ];

      render(
        <TimeSeriesPlot
          data={dataWithNulls}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      // Should preserve null values
      expect(option.series[0].data).toEqual([
        [0, 1.5],
        [1, null],
        [2, 2.0],
      ]);
    });

    it('should use correct line colors for different series', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      // Each series should have a color
      option.series.forEach((series: any) => {
        expect(series.lineStyle).toBeDefined();
        expect(series.lineStyle.color).toBeDefined();
      });
    });
  });

  describe('Performance Optimizations', () => {
    it('should memoize component to prevent unnecessary re-renders', () => {
      const { rerender } = render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const firstRender = screen.getByTestId('echarts-plot');

      // Re-render with same props
      rerender(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const secondRender = screen.getByTestId('echarts-plot');

      // Should be the same instance due to memoization
      expect(firstRender).toBe(secondRender);
    });

    it('should re-render when data changes', () => {
      const { rerender } = render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const newData = [
        [0, 3.5, 4.3],
        [1, 3.8, 4.1],
      ];

      rerender(
        <TimeSeriesPlot
          data={newData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      expect(option.series[0].data).toHaveLength(2);
    });
  });

  describe('Accessibility', () => {
    it('should have appropriate ARIA attributes', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const container = screen.getByTestId('echarts-plot').parentElement;
      expect(container).toHaveAttribute('role', 'img');
      expect(container).toHaveAttribute('aria-label');
    });

    it('should provide text description of plot for screen readers', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const container = screen.getByTestId('echarts-plot').parentElement;
      const ariaLabel = container?.getAttribute('aria-label');

      expect(ariaLabel).toContain('Time series plot');
      expect(ariaLabel).toContain('joint_position_1');
      expect(ariaLabel).toContain('velocity_x');
    });
  });
});
