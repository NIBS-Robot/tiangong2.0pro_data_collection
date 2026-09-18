# Data Model: Responsive Dataset View with Advanced Parquet Plotting

**Feature**: 001-responsive-dataset-view
**Date**: 2025-10-23
**Purpose**: Define TypeScript interfaces and state management structures for responsive layout and interactive data visualization

## Overview

This document defines the data models for:
1. **Responsive Layout State**: Breakpoint detection, sidebar collapse state
2. **Plot Viewport State**: Zoom level, pan position, visible time range
3. **Column Selection State**: Selected data columns, preferences persistence
4. **ECharts Configuration**: Chart options and theme configuration

All models are TypeScript interfaces for frontend state management. No database or backend changes are required.

---

## 1. Responsive Layout Models

### 1.1 Breakpoint

Represents the current responsive breakpoint.

```typescript
/**
 * Responsive breakpoint types matching TailwindCSS conventions
 */
export type Breakpoint = 'mobile' | 'tablet' | 'desktop';

/**
 * Breakpoint thresholds in pixels
 */
export const BREAKPOINTS = {
  mobile: { max: 767 },           // <768px
  tablet: { min: 768, max: 1023 }, // 768-1023px
  desktop: { min: 1024 },         // ≥1024px
} as const;

/**
 * Media query strings for breakpoint detection
 */
export const MEDIA_QUERIES = {
  mobile: '(max-width: 767px)',
  tablet: '(min-width: 768px) and (max-width: 1023px)',
  desktop: '(min-width: 1024px)',
} as const;
```

**Attributes**:
- `mobile`: Screen width < 768px (phones)
- `tablet`: Screen width 768-1023px (tablets)
- `desktop`: Screen width ≥ 1024px (desktops, laptops)

**Validation**:
- Only one breakpoint active at a time
- Determined by `window.matchMedia` API

### 1.2 ResponsiveLayoutState

State for managing responsive layout behavior.

```typescript
export interface ResponsiveLayoutState {
  /**
   * Current responsive breakpoint
   */
  currentBreakpoint: Breakpoint;

  /**
   * Whether sidebar is currently collapsed
   * - mobile: always collapsed (overlay mode)
   * - tablet: can be toggled
   * - desktop: typically expanded
   */
  isSidebarCollapsed: boolean;

  /**
   * Whether mobile navigation overlay is currently visible
   * Only applicable on mobile breakpoint
   */
  isMobileOverlayOpen: boolean;

  /**
   * Whether the layout is in "focused mode" (episode-only view)
   * Activated automatically on mobile, optional on tablet/desktop
   */
  isFocusedMode: boolean;

  /**
   * User preference for sidebar state (persisted in localStorage)
   * null = use default behavior for breakpoint
   */
  sidebarPreference: 'collapsed' | 'expanded' | null;
}
```

**State Transitions**:
- `currentBreakpoint` changes → update `isSidebarCollapsed` based on breakpoint default
- User toggles sidebar → update `is SidebarCollapsed` and persist to `sidebarPreference`
- Mobile: `isSidebarCollapsed` always true, toggle controls `isMobileOverlayOpen`

**Persistence**:
- `sidebarPreference` stored in `localStorage` as `'dataset-sidebar-preference'`
- Restored on page load, overrides default breakpoint behavior

---

## 2. Data Visualization Models

### 2.1 PlotViewport

Represents the current zoom and pan state of the chart.

```typescript
export interface PlotViewport {
  /**
   * Start of visible time range (frame number or timestamp)
   */
  startFrame: number;

  /**
   * End of visible time range (frame number or timestamp)
   */
  endFrame: number;

  /**
   * Total number of frames/points in the dataset
   */
  totalFrames: number;

  /**
   * Current zoom level (1.0 = full view, >1.0 = zoomed in)
   */
  zoomLevel: number;

  /**
   * Pan offset in frames (0 = start of dataset)
   */
  panOffset: number;

  /**
   * Whether viewport is currently being zoomed/panned (for performance optimization)
   */
  isZooming: boolean;
}
```

**Calculated Properties**:
```typescript
// Visible range percentage
const visiblePercentage = ((endFrame - startFrame) / totalFrames) * 100;

// Zoom factor
const zoomFactor = totalFrames / (endFrame - startFrame);
```

**Validation Rules**:
- `0 <= startFrame < endFrame <= totalFrames`
- `zoomLevel >= 1.0` (cannot zoom out beyond full view)
- `panOffset` constrained so `startFrame + panOffset >= 0` and `endFrame + panOffset <= totalFrames`

### 2.2 ColumnSelectionState

State for managing which data columns are selected for plotting.

```typescript
export interface ColumnSelectionState {
  /**
   * All available columns from parquet file
   */
  availableColumns: ColumnInfo[];

  /**
   * Currently selected column names (for plotting)
   */
  selectedColumns: string[];

  /**
   * Search query for filtering column list (when >20 columns)
   */
  searchQuery: string;

  /**
   * Whether "Select All" state is active
   */
  isAllSelected: boolean;

  /**
   * Timestamp of last selection change (for persistence)
   */
  lastModified: number;
}

export interface ColumnInfo {
  /**
   * Column name (from parquet schema)
   */
  name: string;

  /**
   * Data type (numeric types only for plotting)
   */
  dataType: 'int' | 'float' | 'double';

  /**
   * Optional category/group for organizing columns
   * e.g., "joint_positions", "velocities", "forces"
   */
  category?: string;

  /**
   * Min/max values in dataset (for axis scaling)
   */
  range?: {
    min: number;
    max: number;
  };
}
```

**Derived State**:
```typescript
// Filtered columns based on search query
const filteredColumns = availableColumns.filter(col =>
  col.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
  col.category?.toLowerCase().includes(searchQuery.toLowerCase())
);

// Number of selected columns
const selectedCount = selectedColumns.length;
```

**Persistence**:
- Stored in `sessionStorage` as `'dataset-column-selection'`
- Persists across episode navigation within same session
- Cleared on page refresh or new session

```typescript
// SessionStorage schema
interface ColumnSelectionStorage {
  datasetPath: string;         // To invalidate if dataset changes
  selectedColumns: string[];
  timestamp: number;
}
```

### 2.3 EChartsConfiguration

Configuration objects for Apache ECharts library.

```typescript
import type { EChartsOption } from 'echarts';

export interface PlotConfiguration {
  /**
   * ECharts options object (full configuration)
   */
  options: EChartsOption;

  /**
   * Theme name ('light' | 'dark' | custom)
   */
  theme: string;

  /**
   * Renderer type ('canvas' | 'svg')
   * Canvas recommended for large datasets
   */
  renderer: 'canvas' | 'svg';

  /**
   * Locale for axis labels and tooltips
   */
  locale: string;

  /**
   * Performance optimization settings
   */
  performance: {
    /**
     * Enable large dataset mode (>2000 points)
     */
    enableLargeMode: boolean;

    /**
     * Threshold for enabling downsampling
     */
    largeThreshold: number;

    /**
     * Sampling algorithm ('lttb' | 'average' | 'min' | 'max')
     */
    samplingAlgorithm: 'lttb' | 'average' | 'min' | 'max';
  };
}
```

**ECharts Options Structure** (key sections):

```typescript
const chartOptions: EChartsOption = {
  // Chart title
  title: {
    text: 'Episode Data',
    left: 'center'
  },

  // Tooltip (hover display)
  tooltip: {
    trigger: 'axis',
    axisPointer: { type: 'cross' },
    formatter: (params) => {
      // Custom tooltip content with precise values
    }
  },

  // Legend (series toggle)
  legend: {
    type: 'scroll',
    orient: 'horizontal',
    bottom: 0,
    data: selectedColumns,
    selected: {
      // Column name → boolean (visibility)
    }
  },

  // Grid (chart area)
  grid: {
    left: '3%',
    right: '4%',
    bottom: '15%',
    containLabel: true
  },

  // X-axis (time/frame)
  xAxis: {
    type: 'value',
    name: 'Frame',
    nameLocation: 'middle',
    nameGap: 30
  },

  // Y-axis (data values)
  yAxis: {
    type: 'value',
    name: 'Value',
    scale: true  // Auto-scale to data range
  },

  // Data zoom controls
  dataZoom: [
    {
      type: 'inside',        // Mouse wheel + drag zoom
      xAxisIndex: 0,
      zoomOnMouseWheel: true,
      moveOnMouseMove: true,
      preventDefaultMouseMove: false
    },
    {
      type: 'slider',        // Visual slider control
      xAxisIndex: 0,
      bottom: '5%',
      height: 20
    }
  ],

  // Toolbox (reset zoom, download, etc.)
  toolbox: {
    feature: {
      dataZoom: { yAxisIndex: 'none' },
      restore: {},
      saveAsImage: {}
    }
  },

  // Series data (one per selected column)
  series: selectedColumns.map((columnName, index) => ({
    name: columnName,
    type: 'line',
    data: columnData[columnName],  // Array of [frame, value] pairs
    sampling: 'lttb',              // Downsampling algorithm
    large: dataPoints.length > 2000,  // Large dataset mode
    largeThreshold: 2000,
    symbolSize: 0,                 // Hide data point markers (performance)
    lineStyle: {
      width: 2,
      color: PLOT_COLORS[index % PLOT_COLORS.length]
    }
  }))
};
```

**Color Palette**:
```typescript
export const PLOT_COLORS = [
  '#5470c6', '#91cc75', '#fac858', '#ee6666', '#73c0de',
  '#3ba272', '#fc8452', '#9a60b4', '#ea7ccc', '#8dd1e1'
];
```

---

## 3. Hook Return Types

### 3.1 useMediaQuery

```typescript
export interface UseMediaQueryReturn {
  /**
   * Current breakpoint
   */
  breakpoint: Breakpoint;

  /**
   * Convenience booleans for breakpoint checks
   */
  isMobile: boolean;
  isTablet: boolean;
  isDesktop: boolean;

  /**
   * Raw media query matcher (for custom queries)
   */
  matches: (query: string) => boolean;
}
```

### 3.2 useColumnSelection

```typescript
export interface UseColumnSelectionReturn {
  /**
   * Current state
   */
  state: ColumnSelectionState;

  /**
   * Toggle a single column
   */
  toggleColumn: (columnName: string) => void;

  /**
   * Select all columns
   */
  selectAll: () => void;

  /**
   * Deselect all columns
   */
  deselectAll: () => void;

  /**
   * Update search query
   */
  setSearchQuery: (query: string) => void;

  /**
   * Get filtered columns based on search
   */
  getFilteredColumns: () => ColumnInfo[];

  /**
   * Persist current selection to sessionStorage
   */
  saveSelection: () => void;

  /**
   * Restore selection from sessionStorage
   */
  loadSelection: () => void;
}
```

### 3.3 useEChartsZoom

```typescript
export interface UseEChartsZoomReturn {
  /**
   * Current viewport state
   */
  viewport: PlotViewport;

  /**
   * Zoom to specific frame range
   */
  zoomToRange: (startFrame: number, endFrame: number) => void;

  /**
   * Zoom in by factor (e.g., 2.0 = 2x zoom)
   */
  zoomIn: (factor?: number) => void;

  /**
   * Zoom out by factor
   */
  zoomOut: (factor?: number) => void;

  /**
   * Pan by frame count (positive = right, negative = left)
   */
  pan: (frameOffset: number) => void;

  /**
   * Reset to full view
   */
  resetZoom: () => void;

  /**
   * Get ECharts dataZoom configuration for current viewport
   */
  getDataZoomConfig: () => EChartsOption['dataZoom'];
}
```

---

## 4. Component Props Interfaces

### 4.1 TimeSeriesPlot (ECharts-based)

```typescript
export interface TimeSeriesPlotProps {
  /**
   * Chart data in ECharts format
   * Array of series, each containing [frame, value] pairs
   */
  data: SeriesData[];

  /**
   * Column labels (series names)
   */
  labels: string[];

  /**
   * Currently selected columns to plot
   */
  selectedColumns: string[];

  /**
   * Optional viewport state (for controlled zoom)
   */
  viewport?: PlotViewport;

  /**
   * Callback when zoom/pan changes
   */
  onViewportChange?: (viewport: PlotViewport) => void;

  /**
   * Chart height in pixels or CSS string
   */
  height?: number | string;

  /**
   * Performance configuration
   */
  performance?: PlotConfiguration['performance'];
}

interface SeriesData {
  name: string;
  data: Array<[number, number]>;  // [frame, value]
}
```

### 4.2 DataColumnSelector

```typescript
export interface DataColumnSelectorProps {
  /**
   * Available columns from parquet file
   */
  columns: ColumnInfo[];

  /**
   * Currently selected column names
   */
  selectedColumns: string[];

  /**
   * Callback when selection changes
   */
  onSelectionChange: (selectedColumns: string[]) => void;

  /**
   * Whether selector is in compact mode (for mobile)
   */
  compact?: boolean;

  /**
   * Maximum height before scrolling
   */
  maxHeight?: number;
}
```

### 4.3 ResponsiveSidebar

```typescript
export interface ResponsiveSidebarProps {
  /**
   * Sidebar content (episode list, filters, etc.)
   */
  children: React.ReactNode;

  /**
   * Current layout state
   */
  layoutState: ResponsiveLayoutState;

  /**
   * Callback when sidebar toggle is clicked
   */
  onToggle: () => void;

  /**
   * Optional custom width for desktop mode
   */
  desktopWidth?: number;

  /**
   * Optional custom width for tablet mode (collapsed)
   */
  tabletCollapsedWidth?: number;
}
```

---

## 5. Validation Rules

### Column Selection
- At least 1 column must be selected for plotting
- Maximum 20 columns selected simultaneously (performance constraint)
- Only numeric columns (int, float, double) can be selected

### Viewport
- `startFrame` must be less than `endFrame`
- Viewport must contain at least 10 frames (minimum zoom level)
- Maximum zoom level: 1000x (showing 1/1000 of total data)

### Responsive Layout
- Sidebar cannot be expanded on mobile (always overlay mode)
- Focused mode automatically enabled on mobile
- Tablet users can toggle sidebar, but defaults to collapsed

---

## 6. State Management Strategy

**React Context** (not needed - state is local to components)

**Component State** (useState):
- `ResponsiveLayoutState` in parent dataset page component
- `ColumnSelectionState` in ParquetDataVisualization component
- `PlotViewport` in TimeSeriesPlot component

**Custom Hooks**:
- `useMediaQuery` for breakpoint detection
- `useColumnSelection` for column management + persistence
- `useEChartsZoom` for zoom/pan logic

**Persistence**:
- `localStorage`: `sidebarPreference` (user preference)
- `sessionStorage`: `selectedColumns` (per-session state)
- No server-side persistence needed

---

## 7. Type Exports

```typescript
// frontend/src/types/charts.ts
export type {
  Breakpoint,
  ResponsiveLayoutState,
  PlotViewport,
  ColumnSelectionState,
  ColumnInfo,
  PlotConfiguration,
  UseMediaQueryReturn,
  UseColumnSelectionReturn,
  UseEChartsZoomReturn,
  TimeSeriesPlotProps,
  DataColumnSelectorProps,
  ResponsiveSidebarProps,
};

export {
  BREAKPOINTS,
  MEDIA_QUERIES,
  PLOT_COLORS,
};
```

---

## Summary

This data model provides:
1. **Type-safe state management** for responsive layout and data visualization
2. **Clear interfaces** for all components and hooks
3. **Validation rules** to ensure data integrity
4. **Persistence strategy** using browser storage APIs
5. **ECharts integration** with performance optimization configuration

All types are frontend-only; no backend schema changes required.
