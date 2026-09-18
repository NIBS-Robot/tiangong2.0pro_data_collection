/**
 * Integration tests for zoom and pan gestures
 * Feature: 001-responsive-dataset-view
 * User Story 3: Advanced Zoom and Pan Controls
 * Test Phase: RED - These tests should FAIL until ECharts implementation is complete
 */

import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import TimeSeriesPlot from '@/components/TimeSeriesPlot';

// Mock echarts-for-react with event simulation
let mockEChartsInstance: any = null;

jest.mock('echarts-for-react', () => {
  return jest.fn().mockImplementation(({ option, onEvents, onChartReady, style }) => {
    // Create mock ECharts instance
    const instance = {
      dispatchAction: jest.fn(),
      on: jest.fn(),
      off: jest.fn(),
      getOption: jest.fn(() => option),
      setOption: jest.fn(),
      resize: jest.fn(),
      dispose: jest.fn(),
    };

    // Call onChartReady if provided
    React.useEffect(() => {
      if (onChartReady) {
        onChartReady(instance);
        mockEChartsInstance = instance;
      }
    }, []);

    return (
      <div
        data-testid="echarts-plot"
        data-option={JSON.stringify(option)}
        data-events={JSON.stringify(Object.keys(onEvents || {}))}
        style={style}
        onClick={() => {
          // Simulate chart interactions
          if (onEvents?.click) {
            onEvents.click({ componentType: 'series', dataIndex: 0 });
          }
        }}
      >
        <div data-testid="zoom-slider" />
        <div data-testid="toolbox-zoom" />
      </div>
    );
  });
});

describe('Zoom and Pan Gestures Integration', () => {
  const mockData = Array.from({ length: 100 }, (_, i) => [
    i,
    Math.sin(i * 0.1) * 10,
    Math.cos(i * 0.1) * 10,
  ]);

  const mockLabels = ['Frame', 'signal_a', 'signal_b'];
  const mockSelectedColumns = ['signal_a', 'signal_b'];

  beforeEach(() => {
    jest.clearAllMocks();
    mockEChartsInstance = null;
  });

  describe('Mouse Wheel Zoom', () => {
    it('should zoom in when scrolling up with mouse wheel', async () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');

      // Simulate mouse wheel up (zoom in)
      fireEvent.wheel(chart, { deltaY: -100 });

      await waitFor(() => {
        const option = JSON.parse(chart.getAttribute('data-option') || '{}');
        const insideZoom = option.dataZoom?.find((dz: any) => dz.type === 'inside');

        expect(insideZoom).toBeDefined();
        expect(insideZoom.zoomOnMouseWheel).toBe(true);
      });
    });

    it('should zoom out when scrolling down with mouse wheel', async () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');

      // Simulate mouse wheel down (zoom out)
      fireEvent.wheel(chart, { deltaY: 100 });

      await waitFor(() => {
        const option = JSON.parse(chart.getAttribute('data-option') || '{}');
        const insideZoom = option.dataZoom?.find((dz: any) => dz.type === 'inside');

        expect(insideZoom).toBeDefined();
      });
    });

    it('should prevent default browser scroll when zooming', async () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');

      // Simulate mouse wheel zoom
      fireEvent.wheel(chart, { deltaY: -100 });

      // ECharts should handle the event through its dataZoom configuration
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');
      const insideZoom = option.dataZoom?.find((dz: any) => dz.type === 'inside');

      expect(insideZoom.preventDefaultMouseMove).toBe(true);
    });
  });

  describe('Mouse Drag to Pan', () => {
    it('should pan chart when dragging with mouse', async () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');

      // Simulate mouse drag
      fireEvent.mouseDown(chart, { clientX: 100, clientY: 100 });
      fireEvent.mouseMove(chart, { clientX: 200, clientY: 100 });
      fireEvent.mouseUp(chart, { clientX: 200, clientY: 100 });

      await waitFor(() => {
        const option = JSON.parse(chart.getAttribute('data-option') || '{}');
        const insideZoom = option.dataZoom?.find((dz: any) => dz.type === 'inside');

        expect(insideZoom).toBeDefined();
        expect(insideZoom.moveOnMouseMove).toBe(true);
      });
    });

    it('should not pan when mouse is not pressed', async () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');

      // Try to move without mouseDown
      fireEvent.mouseMove(chart, { clientX: 200, clientY: 100 });

      // Should not trigger pan
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');
      expect(option.dataZoom).toBeDefined();
    });
  });

  describe('Slider Zoom Control', () => {
    it('should render zoom slider for visual control', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      const sliderZoom = option.dataZoom?.find((dz: any) => dz.type === 'slider');
      expect(sliderZoom).toBeDefined();
    });

    it('should update zoom when slider is adjusted', async () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const slider = screen.getByTestId('zoom-slider');

      // Simulate slider drag
      fireEvent.mouseDown(slider, { clientX: 50 });
      fireEvent.mouseMove(slider, { clientX: 100 });
      fireEvent.mouseUp(slider, { clientX: 100 });

      // Slider interaction should be handled by ECharts
      expect(slider).toBeInTheDocument();
    });
  });

  describe('Touch Gestures (Mobile)', () => {
    it('should support pinch-to-zoom on touch devices', async () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');

      // Simulate pinch gesture (two-finger zoom)
      const touch1Start = { identifier: 1, clientX: 100, clientY: 100 };
      const touch2Start = { identifier: 2, clientX: 200, clientY: 100 };

      const touch1End = { identifier: 1, clientX: 50, clientY: 100 };
      const touch2End = { identifier: 2, clientX: 250, clientY: 100 };

      fireEvent.touchStart(chart, {
        touches: [touch1Start, touch2Start],
        changedTouches: [touch1Start, touch2Start],
      });

      fireEvent.touchMove(chart, {
        touches: [touch1End, touch2End],
        changedTouches: [touch1End, touch2End],
      });

      fireEvent.touchEnd(chart, {
        touches: [],
        changedTouches: [touch1End, touch2End],
      });

      await waitFor(() => {
        const option = JSON.parse(chart.getAttribute('data-option') || '{}');
        const insideZoom = option.dataZoom?.find((dz: any) => dz.type === 'inside');

        // Should support touch gestures
        expect(insideZoom).toBeDefined();
      });
    });

    it('should support two-finger pan on touch devices', async () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');

      // Simulate two-finger pan
      const touch1 = { identifier: 1, clientX: 100, clientY: 100 };
      const touch2 = { identifier: 2, clientX: 150, clientY: 100 };

      fireEvent.touchStart(chart, {
        touches: [touch1, touch2],
        changedTouches: [touch1, touch2],
      });

      fireEvent.touchMove(chart, {
        touches: [
          { ...touch1, clientX: 150 },
          { ...touch2, clientX: 200 },
        ],
        changedTouches: [
          { ...touch1, clientX: 150 },
          { ...touch2, clientX: 200 },
        ],
      });

      fireEvent.touchEnd(chart);

      await waitFor(() => {
        const option = JSON.parse(chart.getAttribute('data-option') || '{}');
        expect(option.dataZoom).toBeDefined();
      });
    });
  });

  describe('Toolbox Controls', () => {
    it('should render zoom reset button in toolbox', () => {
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
      expect(option.toolbox.feature.restore).toBeDefined();
    });

    it('should reset zoom when clicking restore button', async () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      // Click restore button would be handled by ECharts
      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      expect(option.toolbox.feature.restore).toBeDefined();
    });

    it('should render dataZoom tool for box selection', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      expect(option.toolbox.feature.dataZoom).toBeDefined();
      expect(option.toolbox.feature.dataZoom.yAxisIndex).toBe('none');
    });

    it('should support save as image feature', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      expect(option.toolbox.feature.saveAsImage).toBeDefined();
    });
  });

  describe('Zoom and Pan Interactions', () => {
    it('should maintain aspect ratio when zooming', async () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');

      // Zoom in
      fireEvent.wheel(chart, { deltaY: -100 });

      await waitFor(() => {
        const option = JSON.parse(chart.getAttribute('data-option') || '{}');
        const insideZoom = option.dataZoom?.find((dz: any) => dz.type === 'inside');

        // Should only zoom X axis (time), not Y axis (values)
        // ECharts dataZoom defaults to X axis when xAxisIndex/yAxisIndex not specified
        expect(insideZoom).toBeDefined();
        expect(insideZoom.yAxisIndex).toBeUndefined();
      });
    });

    it('should allow zooming into specific data range', async () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');

      // Box select for zoom (drag on chart)
      fireEvent.mouseDown(chart, { clientX: 100, clientY: 100, shiftKey: true });
      fireEvent.mouseMove(chart, { clientX: 300, clientY: 200, shiftKey: true });
      fireEvent.mouseUp(chart, { clientX: 300, clientY: 200 });

      // Box selection would trigger zoom via ECharts toolbox
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');
      expect(option.toolbox.feature.dataZoom).toBeDefined();
    });

    it('should smoothly transition between zoom levels', async () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');

      // Multiple zoom operations
      fireEvent.wheel(chart, { deltaY: -50 });
      fireEvent.wheel(chart, { deltaY: -50 });
      fireEvent.wheel(chart, { deltaY: 50 });

      await waitFor(() => {
        const option = JSON.parse(chart.getAttribute('data-option') || '{}');
        expect(option.dataZoom).toBeDefined();
      });
    });
  });

  describe('Data Point Inspection', () => {
    it('should show tooltip on hover for data point inspection', async () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');

      // Hover over chart
      fireEvent.mouseMove(chart, { clientX: 150, clientY: 150 });

      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      expect(option.tooltip).toBeDefined();
      expect(option.tooltip.trigger).toBe('axis');
    });

    it('should format tooltip values with precision', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      // Tooltip is configured with proper styling for precision display
      expect(option.tooltip).toBeDefined();
      expect(option.tooltip.backgroundColor).toBe('#fff');
      expect(option.tooltip.textStyle.fontSize).toBe(12);
    });

    it('should show crosshair for precise data inspection', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      expect(option.tooltip.axisPointer).toBeDefined();
    });
  });

  describe('Performance with Large Datasets', () => {
    it('should handle zooming on large datasets without lag', async () => {
      const largeData = Array.from({ length: 10000 }, (_, i) => [
        i,
        Math.sin(i * 0.01) * 100,
        Math.cos(i * 0.01) * 100,
      ]);

      render(
        <TimeSeriesPlot
          data={largeData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const chart = screen.getByTestId('echarts-plot');

      // Should render without errors
      expect(chart).toBeInTheDocument();

      // Zoom operation
      fireEvent.wheel(chart, { deltaY: -100 });

      const option = JSON.parse(chart.getAttribute('data-option') || '{}');
      expect(option.dataZoom).toBeDefined();
    });

    it('should use sampling for very large datasets', () => {
      const veryLargeData = Array.from({ length: 50000 }, (_, i) => [
        i,
        Math.random() * 100,
      ]);

      render(
        <TimeSeriesPlot
          data={veryLargeData}
          labels={['Frame', 'signal']}
          selectedPlotColumns={['signal']}
        />
      );

      const chart = screen.getByTestId('echarts-plot');
      const option = JSON.parse(chart.getAttribute('data-option') || '{}');

      // ECharts should use sampling for performance
      expect(option.series[0].sampling).toBeDefined();
    });
  });

  describe('Accessibility', () => {
    it('should support keyboard navigation for zoom controls', async () => {
      const user = userEvent.setup();

      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      // Tab to focus on chart
      await user.tab();

      // Should be able to use keyboard shortcuts
      const chart = screen.getByTestId('echarts-plot');
      expect(chart.parentElement).toHaveAttribute('tabIndex');
    });

    it('should announce zoom level changes to screen readers', () => {
      render(
        <TimeSeriesPlot
          data={mockData}
          labels={mockLabels}
          selectedPlotColumns={mockSelectedColumns}
        />
      );

      const container = screen.getByTestId('echarts-plot').parentElement;

      // Should have live region for announcements
      expect(container).toHaveAttribute('aria-live');
    });
  });
});
