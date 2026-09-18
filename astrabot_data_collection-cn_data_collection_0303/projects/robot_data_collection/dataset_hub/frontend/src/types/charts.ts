/**
 * TypeScript type definitions for responsive dataset view charts
 * Feature: 001-responsive-dataset-view
 * Based on: specs/001-responsive-dataset-view/data-model.md
 */

import type { EChartsOption } from 'echarts';

// ============================================================================
// Responsive Layout Types
// ============================================================================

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

/**
 * State for managing responsive layout behavior
 */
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

// ============================================================================
// Data Visualization Types
// ============================================================================

/**
 * Represents the current zoom and pan state of the chart
 */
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

/**
 * Information about a data column from parquet file
 * R010: Added dimensionCount for fine-grained dimension selection
 */
export interface ColumnInfo {
  /**
   * Column name (from parquet schema)
   */
  name: string;

  /**
   * Display name for UI (user-friendly label)
   */
  displayName: string;

  /**
   * Data type (simplified for UI filtering)
   */
  type: 'numeric' | 'other';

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

  /**
   * R010: Number of dimensions for multi-dimensional columns
   * e.g., 6 for a 6D joint_positions array
   * undefined or 1 for scalar columns
   */
  dimensionCount?: number;
}

/**
 * R012: Dimension selection state for columns
 * Maps column name to selected dimensions ('all' or array of dimension indices)
 */
export interface ColumnDimensionSelection {
  [columnName: string]: 'all' | number[];
}

/**
 * State for managing which data columns are selected for plotting
 */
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

/**
 * SessionStorage schema for column selection persistence
 */
export interface ColumnSelectionStorage {
  datasetPath: string;         // To invalidate if dataset changes
  selectedColumns: string[];
  timestamp: number;
}

/**
 * Configuration objects for Apache ECharts library
 */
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

/**
 * Series data in ECharts format
 */
export interface SeriesData {
  name: string;
  data: Array<[number, number]>;  // [frame, value]
}

// ============================================================================
// Hook Return Types
// ============================================================================

/**
 * Return type for useMediaQuery hook
 */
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

/**
 * Return type for useColumnSelection hook
 */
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

/**
 * Return type for useEChartsZoom hook
 */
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

// ============================================================================
// Component Props Interfaces
// ============================================================================

/**
 * Props for TimeSeriesPlot component (ECharts-based)
 */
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

/**
 * Props for DataColumnSelector component
 */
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

/**
 * Props for ResponsiveSidebar component
 */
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

// ============================================================================
// Color Palette
// ============================================================================

/**
 * Default color palette for chart series
 */
export const PLOT_COLORS = [
  '#5470c6', '#91cc75', '#fac858', '#ee6666', '#73c0de',
  '#3ba272', '#fc8452', '#9a60b4', '#ea7ccc', '#8dd1e1'
] as const;
