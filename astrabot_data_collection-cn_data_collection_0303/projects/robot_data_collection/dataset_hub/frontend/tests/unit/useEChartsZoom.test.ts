/**
 * Unit tests for useEChartsZoom hook
 * Feature: 001-responsive-dataset-view
 * User Story 3: Advanced Zoom and Pan Controls
 * Test Phase: RED - These tests should FAIL until implementation is complete
 */

import { renderHook, act } from '@testing-library/react';
import { useEChartsZoom } from '@/hooks/useEChartsZoom';

describe('useEChartsZoom', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  describe('Initialization', () => {
    it('should initialize with default zoom state', () => {
      const { result } = renderHook(() => useEChartsZoom());

      expect(result.current.zoomState).toBeDefined();
      expect(result.current.zoomState.start).toBe(0);
      expect(result.current.zoomState.end).toBe(100);
    });

    it('should initialize with custom initial zoom range', () => {
      const { result } = renderHook(() =>
        useEChartsZoom({ initialStart: 20, initialEnd: 80 })
      );

      expect(result.current.zoomState.start).toBe(20);
      expect(result.current.zoomState.end).toBe(80);
    });

    it('should provide chart reference', () => {
      const { result } = renderHook(() => useEChartsZoom());

      expect(result.current.chartRef).toBeDefined();
      expect(result.current.chartRef.current).toBeNull();
    });
  });

  describe('Zoom Controls', () => {
    it('should zoom in by decreasing the range', () => {
      const { result } = renderHook(() => useEChartsZoom());

      act(() => {
        result.current.handleZoomIn();
      });

      const range = result.current.zoomState.end - result.current.zoomState.start;
      expect(range).toBeLessThan(100);
    });

    it('should zoom out by increasing the range', () => {
      const { result } = renderHook(() =>
        useEChartsZoom({ initialStart: 30, initialEnd: 70 })
      );

      const initialRange = 70 - 30;

      act(() => {
        result.current.handleZoomOut();
      });

      const newRange = result.current.zoomState.end - result.current.zoomState.start;
      expect(newRange).toBeGreaterThan(initialRange);
    });

    it('should not zoom out beyond 100% range', () => {
      const { result } = renderHook(() => useEChartsZoom());

      // Already at full range
      act(() => {
        result.current.handleZoomOut();
      });

      expect(result.current.zoomState.start).toBe(0);
      expect(result.current.zoomState.end).toBe(100);
    });

    it('should reset zoom to full range', () => {
      const { result } = renderHook(() =>
        useEChartsZoom({ initialStart: 30, initialEnd: 70 })
      );

      act(() => {
        result.current.handleResetZoom();
      });

      expect(result.current.zoomState.start).toBe(0);
      expect(result.current.zoomState.end).toBe(100);
    });

    it('should maintain center point when zooming in', () => {
      const { result } = renderHook(() =>
        useEChartsZoom({ initialStart: 0, initialEnd: 100 })
      );

      act(() => {
        result.current.handleZoomIn();
      });

      const center =
        (result.current.zoomState.start + result.current.zoomState.end) / 2;

      // Center should be around 50 (middle of chart)
      expect(center).toBeCloseTo(50, 0);
    });
  });

  describe('Pan Controls', () => {
    it('should pan left by moving the zoom window', () => {
      const { result } = renderHook(() =>
        useEChartsZoom({ initialStart: 30, initialEnd: 70 })
      );

      act(() => {
        result.current.handlePanLeft();
      });

      expect(result.current.zoomState.start).toBeLessThan(30);
      expect(result.current.zoomState.end).toBeLessThan(70);
    });

    it('should pan right by moving the zoom window', () => {
      const { result } = renderHook(() =>
        useEChartsZoom({ initialStart: 30, initialEnd: 70 })
      );

      act(() => {
        result.current.handlePanRight();
      });

      expect(result.current.zoomState.start).toBeGreaterThan(30);
      expect(result.current.zoomState.end).toBeGreaterThan(70);
    });

    it('should not pan left beyond 0', () => {
      const { result } = renderHook(() =>
        useEChartsZoom({ initialStart: 5, initialEnd: 45 })
      );

      // Pan multiple times to hit boundary
      act(() => {
        result.current.handlePanLeft();
        result.current.handlePanLeft();
        result.current.handlePanLeft();
      });

      expect(result.current.zoomState.start).toBeGreaterThanOrEqual(0);
    });

    it('should not pan right beyond 100', () => {
      const { result } = renderHook(() =>
        useEChartsZoom({ initialStart: 55, initialEnd: 95 })
      );

      // Pan multiple times to hit boundary
      act(() => {
        result.current.handlePanRight();
        result.current.handlePanRight();
        result.current.handlePanRight();
      });

      expect(result.current.zoomState.end).toBeLessThanOrEqual(100);
    });

    it('should maintain zoom range when panning', () => {
      const { result } = renderHook(() =>
        useEChartsZoom({ initialStart: 30, initialEnd: 70 })
      );

      const initialRange = 70 - 30;

      act(() => {
        result.current.handlePanLeft();
      });

      const newRange =
        result.current.zoomState.end - result.current.zoomState.start;
      expect(newRange).toBe(initialRange);
    });
  });

  describe('ECharts DataZoom Configuration', () => {
    it('should generate dataZoom configuration for ECharts', () => {
      const { result } = renderHook(() => useEChartsZoom());

      const config = result.current.getDataZoomConfig();

      expect(config).toBeDefined();
      expect(Array.isArray(config)).toBe(true);
      expect(config.length).toBeGreaterThan(0);
    });

    it('should include inside zoom for mouse wheel support', () => {
      const { result } = renderHook(() => useEChartsZoom());

      const config = result.current.getDataZoomConfig();
      const insideZoom = config.find((dz: any) => dz.type === 'inside');

      expect(insideZoom).toBeDefined();
      expect(insideZoom.zoomOnMouseWheel).toBe(true);
      expect(insideZoom.moveOnMouseMove).toBe(true);
    });

    it('should include slider zoom for visual control', () => {
      const { result } = renderHook(() => useEChartsZoom());

      const config = result.current.getDataZoomConfig();
      const sliderZoom = config.find((dz: any) => dz.type === 'slider');

      expect(sliderZoom).toBeDefined();
    });

    it('should reflect current zoom state in configuration', () => {
      const { result } = renderHook(() =>
        useEChartsZoom({ initialStart: 25, initialEnd: 75 })
      );

      const config = result.current.getDataZoomConfig();
      const insideZoom = config.find((dz: any) => dz.type === 'inside');

      expect(insideZoom.start).toBe(25);
      expect(insideZoom.end).toBe(75);
    });

    it('should update configuration when zoom state changes', () => {
      const { result } = renderHook(() => useEChartsZoom());

      act(() => {
        result.current.handleZoomIn();
      });

      const config = result.current.getDataZoomConfig();
      const insideZoom = config.find((dz: any) => dz.type === 'inside');

      expect(insideZoom.start).toBeGreaterThan(0);
      expect(insideZoom.end).toBeLessThan(100);
    });
  });

  describe('Toolbox Configuration', () => {
    it('should generate toolbox configuration with zoom features', () => {
      const { result } = renderHook(() => useEChartsZoom());

      const config = result.current.getToolboxConfig();

      expect(config).toBeDefined();
      expect(config.feature).toBeDefined();
    });

    it('should include dataZoom tool in toolbox', () => {
      const { result } = renderHook(() => useEChartsZoom());

      const config = result.current.getToolboxConfig();

      expect(config.feature.dataZoom).toBeDefined();
      expect(config.feature.dataZoom.yAxisIndex).toBe('none');
    });

    it('should include restore tool in toolbox', () => {
      const { result } = renderHook(() => useEChartsZoom());

      const config = result.current.getToolboxConfig();

      expect(config.feature.restore).toBeDefined();
    });

    it('should include save as image tool in toolbox', () => {
      const { result } = renderHook(() => useEChartsZoom());

      const config = result.current.getToolboxConfig();

      expect(config.feature.saveAsImage).toBeDefined();
    });
  });

  describe('Event Handlers', () => {
    it('should handle dataZoom event from ECharts', () => {
      const { result } = renderHook(() => useEChartsZoom());

      const zoomEvent = {
        batch: [{ start: 20, end: 80 }],
      };

      act(() => {
        result.current.onDataZoom(zoomEvent);
      });

      expect(result.current.zoomState.start).toBe(20);
      expect(result.current.zoomState.end).toBe(80);
    });

    it('should call onZoomChange callback when zoom changes', () => {
      const onZoomChange = jest.fn();

      const { result } = renderHook(() =>
        useEChartsZoom({ onZoomChange })
      );

      act(() => {
        result.current.handleZoomIn();
      });

      expect(onZoomChange).toHaveBeenCalled();
      expect(onZoomChange).toHaveBeenCalledWith(
        expect.objectContaining({
          start: expect.any(Number),
          end: expect.any(Number),
        })
      );
    });

    it('should not trigger callback if zoom state does not change', () => {
      const onZoomChange = jest.fn();

      const { result } = renderHook(() =>
        useEChartsZoom({ onZoomChange })
      );

      // Already at full range, zoom out should not change state
      act(() => {
        result.current.handleZoomOut();
      });

      expect(onZoomChange).not.toHaveBeenCalled();
    });
  });

  describe('Touch Gesture Support', () => {
    it('should enable pinch-to-zoom configuration', () => {
      const { result } = renderHook(() => useEChartsZoom());

      const config = result.current.getDataZoomConfig();
      const insideZoom = config.find((dz: any) => dz.type === 'inside');

      // Should support touch gestures
      expect(insideZoom.zoomOnMouseWheel).toBe(true);
      expect(insideZoom.moveOnMouseMove).toBe(true);
    });

    it('should allow disabling touch gestures', () => {
      const { result } = renderHook(() =>
        useEChartsZoom({ enableTouchGestures: false })
      );

      const config = result.current.getDataZoomConfig();
      const insideZoom = config.find((dz: any) => dz.type === 'inside');

      expect(insideZoom.disabled).toBe(true);
    });
  });

  describe('Zoom Limits', () => {
    it('should enforce minimum zoom range', () => {
      const { result } = renderHook(() =>
        useEChartsZoom({ minZoomRange: 10 })
      );

      // Zoom in many times
      act(() => {
        for (let i = 0; i < 20; i++) {
          result.current.handleZoomIn();
        }
      });

      const range =
        result.current.zoomState.end - result.current.zoomState.start;

      expect(range).toBeGreaterThanOrEqual(10);
    });

    it('should enforce maximum zoom range', () => {
      const { result } = renderHook(() =>
        useEChartsZoom({ initialStart: 40, initialEnd: 60, maxZoomRange: 80 })
      );

      // Zoom out many times
      act(() => {
        for (let i = 0; i < 10; i++) {
          result.current.handleZoomOut();
        }
      });

      const range =
        result.current.zoomState.end - result.current.zoomState.start;

      expect(range).toBeLessThanOrEqual(80);
    });
  });

  describe('Programmatic Zoom', () => {
    it('should allow setting zoom range programmatically', () => {
      const { result } = renderHook(() => useEChartsZoom());

      act(() => {
        result.current.setZoomRange(10, 90);
      });

      expect(result.current.zoomState.start).toBe(10);
      expect(result.current.zoomState.end).toBe(90);
    });

    it('should validate programmatic zoom ranges', () => {
      const { result } = renderHook(() => useEChartsZoom());

      act(() => {
        result.current.setZoomRange(-10, 110);
      });

      // Should clamp to valid range
      expect(result.current.zoomState.start).toBeGreaterThanOrEqual(0);
      expect(result.current.zoomState.end).toBeLessThanOrEqual(100);
    });

    it('should zoom to specific data range', () => {
      const { result } = renderHook(() => useEChartsZoom());

      act(() => {
        result.current.zoomToDataRange(100, 500, 1000);
      });

      // Should zoom to show frames 100-500 out of 1000 total
      expect(result.current.zoomState.start).toBeCloseTo(10, 0);
      expect(result.current.zoomState.end).toBeCloseTo(50, 0);
    });
  });
});
