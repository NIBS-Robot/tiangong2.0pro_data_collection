/**
 * ECharts Zoom Hook
 * Feature: 001-responsive-dataset-view
 * User Story 3: Advanced Zoom and Pan Controls
 * Implements: T051 - Zoom/pan state management for ECharts
 */

'use client';

import { useState, useCallback, useRef } from 'react';
import type { EChartsOption } from 'echarts';

export interface ZoomState {
  start: number;
  end: number;
}

export interface UseEChartsZoomOptions {
  initialStart?: number;
  initialEnd?: number;
  minZoomRange?: number;
  maxZoomRange?: number;
  enableTouchGestures?: boolean;
  onZoomChange?: (state: ZoomState) => void;
}

interface DataZoomConfig {
  type: string;
  start: number;
  end: number;
  zoomOnMouseWheel?: boolean;
  moveOnMouseMove?: boolean;
  preventDefaultMouseMove?: boolean;
  disabled?: boolean;
  height?: number;
  bottom?: number;
  brushSelect?: boolean;
}

interface DataZoomEvent {
  batch?: Array<{ start: number; end: number }>;
}

export interface UseEChartsZoomReturn {
  // State
  zoomState: ZoomState;
  chartRef: React.RefObject<unknown>;

  // Zoom controls
  handleZoomIn: () => void;
  handleZoomOut: () => void;
  handleResetZoom: () => void;

  // Pan controls
  handlePanLeft: () => void;
  handlePanRight: () => void;

  // Programmatic controls
  setZoomRange: (start: number, end: number) => void;
  zoomToDataRange: (startFrame: number, endFrame: number, totalFrames: number) => void;

  // Configuration generators
  getDataZoomConfig: () => DataZoomConfig[];
  getToolboxConfig: () => Record<string, unknown>;

  // Event handlers
  onDataZoom: (event: DataZoomEvent) => void;
}

const DEFAULT_ZOOM_STEP = 10; // Percentage to zoom in/out
const DEFAULT_PAN_STEP = 15; // Percentage to pan left/right
const MIN_ZOOM_RANGE = 5; // Minimum zoom range (5%)
const MAX_ZOOM_RANGE = 100; // Maximum zoom range (100%)

/**
 * Custom hook for managing ECharts zoom and pan state
 *
 * Features:
 * - Mouse wheel zoom
 * - Drag to pan
 * - Touch gestures (pinch-to-zoom, two-finger pan)
 * - Programmatic zoom control
 * - Zoom limits enforcement
 * - Reset to full view
 *
 * @param options - Configuration options
 * @returns Zoom state and control functions
 *
 * @example
 * ```tsx
 * const {
 *   zoomState,
 *   handleZoomIn,
 *   handleZoomOut,
 *   handleResetZoom,
 *   getDataZoomConfig,
 *   getToolboxConfig
 * } = useEChartsZoom();
 * ```
 */
export function useEChartsZoom(
  options: UseEChartsZoomOptions = {}
): UseEChartsZoomReturn {
  const {
    initialStart = 0,
    initialEnd = 100,
    minZoomRange = MIN_ZOOM_RANGE,
    maxZoomRange = MAX_ZOOM_RANGE,
    enableTouchGestures = true,
    onZoomChange,
  } = options;

  const [zoomState, setZoomState] = useState<ZoomState>({
    start: initialStart,
    end: initialEnd,
  });

  const chartRef = useRef<unknown>(null);

  // Clamp value to valid range
  const clamp = useCallback((value: number, min: number, max: number) => {
    return Math.max(min, Math.min(max, value));
  }, []);

  // Update zoom state with validation
  const updateZoomState = useCallback((newStart: number, newEnd: number) => {
    const clampedStart = clamp(newStart, 0, 100);
    const clampedEnd = clamp(newEnd, 0, 100);

    // Ensure start < end
    if (clampedStart >= clampedEnd) {
      return;
    }

    // Enforce min/max range
    const range = clampedEnd - clampedStart;
    if (range < minZoomRange || range > maxZoomRange) {
      return;
    }

    const newState = { start: clampedStart, end: clampedEnd };
    setZoomState(newState);

    if (onZoomChange) {
      onZoomChange(newState);
    }
  }, [clamp, minZoomRange, maxZoomRange, onZoomChange]);

  // Zoom in by reducing the range, centered on midpoint
  const handleZoomIn = useCallback(() => {
    const currentRange = zoomState.end - zoomState.start;
    const newRange = Math.max(currentRange - DEFAULT_ZOOM_STEP, minZoomRange);

    if (newRange === currentRange) {
      return; // Already at minimum zoom
    }

    const center = (zoomState.start + zoomState.end) / 2;
    const halfNewRange = newRange / 2;

    const newStart = center - halfNewRange;
    const newEnd = center + halfNewRange;

    updateZoomState(newStart, newEnd);
  }, [zoomState, minZoomRange, updateZoomState]);

  // Zoom out by increasing the range
  const handleZoomOut = useCallback(() => {
    const currentRange = zoomState.end - zoomState.start;
    const newRange = Math.min(currentRange + DEFAULT_ZOOM_STEP, maxZoomRange);

    if (newRange === currentRange) {
      return; // Already at maximum zoom
    }

    const center = (zoomState.start + zoomState.end) / 2;
    const halfNewRange = newRange / 2;

    let newStart = center - halfNewRange;
    let newEnd = center + halfNewRange;

    // Clamp to boundaries
    if (newStart < 0) {
      newStart = 0;
      newEnd = newRange;
    } else if (newEnd > 100) {
      newEnd = 100;
      newStart = 100 - newRange;
    }

    updateZoomState(newStart, newEnd);
  }, [zoomState, maxZoomRange, updateZoomState]);

  // Reset to full view
  const handleResetZoom = useCallback(() => {
    updateZoomState(0, 100);
  }, [updateZoomState]);

  // Pan left (earlier in timeline)
  const handlePanLeft = useCallback(() => {
    const range = zoomState.end - zoomState.start;
    const panAmount = Math.min(DEFAULT_PAN_STEP, zoomState.start);

    const newStart = zoomState.start - panAmount;
    const newEnd = zoomState.end - panAmount;

    if (newStart < 0) {
      updateZoomState(0, range);
    } else {
      updateZoomState(newStart, newEnd);
    }
  }, [zoomState, updateZoomState]);

  // Pan right (later in timeline)
  const handlePanRight = useCallback(() => {
    const range = zoomState.end - zoomState.start;
    const remainingSpace = 100 - zoomState.end;
    const panAmount = Math.min(DEFAULT_PAN_STEP, remainingSpace);

    const newStart = zoomState.start + panAmount;
    const newEnd = zoomState.end + panAmount;

    if (newEnd > 100) {
      updateZoomState(100 - range, 100);
    } else {
      updateZoomState(newStart, newEnd);
    }
  }, [zoomState, updateZoomState]);

  // Set zoom range programmatically
  const setZoomRange = useCallback((start: number, end: number) => {
    updateZoomState(start, end);
  }, [updateZoomState]);

  // Zoom to specific data range
  const zoomToDataRange = useCallback(
    (startFrame: number, endFrame: number, totalFrames: number) => {
      const startPercent = (startFrame / totalFrames) * 100;
      const endPercent = (endFrame / totalFrames) * 100;

      updateZoomState(startPercent, endPercent);
    },
    [updateZoomState]
  );

  // Generate dataZoom configuration for ECharts
  const getDataZoomConfig = useCallback(() => {
    return [
      {
        type: 'inside',
        start: zoomState.start,
        end: zoomState.end,
        zoomOnMouseWheel: true,
        moveOnMouseMove: true,
        preventDefaultMouseMove: true,
        disabled: !enableTouchGestures,
      },
      {
        type: 'slider',
        start: zoomState.start,
        end: zoomState.end,
        height: 30,
        bottom: 10,
        brushSelect: false,
      },
    ];
  }, [zoomState, enableTouchGestures]);

  // Generate toolbox configuration for ECharts
  const getToolboxConfig = useCallback(() => {
    return {
      show: true,
      feature: {
        dataZoom: {
          yAxisIndex: 'none',
          title: {
            zoom: 'Area Zoom',
            back: 'Reset Zoom',
          },
        },
        restore: {
          title: 'Restore',
        },
        saveAsImage: {
          title: 'Save as Image',
          pixelRatio: 2,
        },
      },
      right: 20,
      top: 10,
    };
  }, []);

  // Handle dataZoom event from ECharts
  const onDataZoom = useCallback((event: DataZoomEvent) => {
    if (event && event.batch && event.batch.length > 0) {
      const { start, end } = event.batch[0];
      setZoomState({ start, end });

      if (onZoomChange) {
        onZoomChange({ start, end });
      }
    }
  }, [onZoomChange]);

  return {
    zoomState,
    chartRef,
    handleZoomIn,
    handleZoomOut,
    handleResetZoom,
    handlePanLeft,
    handlePanRight,
    setZoomRange,
    zoomToDataRange,
    getDataZoomConfig,
    getToolboxConfig,
    onDataZoom,
  };
}
