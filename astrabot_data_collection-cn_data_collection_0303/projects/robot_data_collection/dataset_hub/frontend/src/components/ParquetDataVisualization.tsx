'use client';

import { useState, useMemo, useCallback, useEffect, useTransition } from 'react';
import { useParquetData } from '@/hooks/useParquetData';
import dynamic from 'next/dynamic';
import DataColumnSelector from '@/components/ui/DataColumnSelector';
import DimensionSelector from '@/components/ui/DimensionSelector';
import type { ColumnInfo, ColumnDimensionSelection } from '@/types/charts';

// Dynamically import the time series plot component
const TimeSeriesPlot = dynamic(() => import('./TimeSeriesPlot'), {
  ssr: false,
  loading: () => <div className="text-center text-gray-500 py-8">Loading chart...</div>
});

interface ParquetDataVisualizationProps {
  url: string;
  currentFrame: number;
  totalFrames: number;
  effectiveStartFrame?: number;
  effectiveEndFrame?: number;
  onFrameChange: (frame: number) => void;
  datasetInfo?: import('@/types/api').DatasetInfo;
}

interface DataRow {
  [key: string]: unknown;
}

export default function ParquetDataVisualization({
  url,
  currentFrame,
  totalFrames,
  effectiveStartFrame = 0,
  effectiveEndFrame,
  onFrameChange: _onFrameChange, // eslint-disable-line @typescript-eslint/no-unused-vars
  datasetInfo
}: ParquetDataVisualizationProps) {
  // R004-R006: Removed viewMode state and table-related state variables
  const [selectedPlotColumns, setSelectedPlotColumns] = useState<string[]>([]);
  const [preprocessMode, setPreprocessMode] = useState<'raw' | 'diff' | 'normalize' | 'detrend'>('raw');
  const [columnsToPlot, setColumnsToPlot] = useState<string[]>([]); // Columns that are actually being plotted
  const [preprocessModeToPlot, setPreprocessModeToPlot] = useState<'raw' | 'diff' | 'normalize' | 'detrend'>('raw');
  const [isPending, startTransition] = useTransition();
  const [isGeneratingPlot, setIsGeneratingPlot] = useState(false);

  // R012: Dimension selection state - default 'all' for each column
  const [columnDimensions, setColumnDimensions] = useState<ColumnDimensionSelection>({});
  const [dimensionsToPlot, setDimensionsToPlot] = useState<ColumnDimensionSelection>({});

  // Calculate how much data we need based on effective range
  const effectiveEndFrameValue = effectiveEndFrame ?? (effectiveStartFrame + totalFrames - 1);
  const maxRowsNeeded = effectiveEndFrameValue + 1; // +1 because frame indices are 0-based

  const { data: rawData, metadata, loading, error, progress } = useParquetData({
    url,
    maxRows: Math.max(maxRowsNeeded, totalFrames * 2) // Load enough data for time-series
  });

  // Filter data to effective frame range once after loading
  const data = useMemo(() => {
    if (!rawData.length) return [];

    // Filter to effective frame range (inclusive)
    const startIndex = effectiveStartFrame;
    const endIndex = effectiveEndFrameValue + 1; // +1 because slice is exclusive of end
    return rawData.slice(startIndex, endIndex);
  }, [rawData, effectiveStartFrame, effectiveEndFrameValue]);

  // Get available feature columns from dataset info
  const availableFeatureColumns = useMemo(() => {
    if (!metadata?.columns) {
      return [];
    }

    let features: Record<string, unknown> | undefined;

    // Try to get features from structured info_meta_obj first
    if (datasetInfo?.info_meta_obj?.features) {
      features = datasetInfo.info_meta_obj.features;
    }
    // Fallback to raw info_meta if structured version failed validation
    else if (datasetInfo?.info_meta?.features && typeof datasetInfo.info_meta.features === 'object') {
      features = datasetInfo.info_meta.features as Record<string, unknown>;
    }

    if (!features) {
      console.warn('No features found in either info_meta_obj or info_meta, returning empty array');
      return []; // Force empty to show debug info
    }

    // Filter parquet columns to only include those that are keys in dataset features
    const featureKeys = Object.keys(features);

    const filtered = metadata.columns.filter(col => featureKeys.includes(col.name));

    return filtered;
  }, [metadata, datasetInfo]);

  // Convert to ColumnInfo format for DataColumnSelector
  // R010: Detect dimension count for multi-dimensional columns
  const columnInfoList = useMemo((): ColumnInfo[] => {
    return availableFeatureColumns.map(col => {
      // Check if column has array/vector data to determine dimensionCount
      let dimensionCount: number | undefined = undefined;
      if (data.length > 0) {
        const sampleValue = data[0]?.[col.name];
        if (Array.isArray(sampleValue) && sampleValue.length > 0) {
          dimensionCount = sampleValue.length;
        }
      }

      return {
        name: col.name,
        displayName: col.name,
        type: col.type === 'int64' || col.type === 'float64' || col.type === 'double' ? 'numeric' : 'other',
        category: 'Features',
        dimensionCount, // R010: Add dimension metadata
      };
    });
  }, [availableFeatureColumns, data]);

  // No auto-selection - user must explicitly select columns to plot

  // Data preprocessing functions
  const preprocessData = useCallback((rawData: number[]): number[] => {
    if (rawData.length === 0) return rawData;

    switch (preprocessMode) {
      case 'diff':
        // First difference: y[i] = x[i] - x[i-1]
        return rawData.map((val, idx) => idx === 0 ? 0 : val - rawData[idx - 1]);

      case 'normalize':
        // Min-max normalization to [0, 1]
        const min = Math.min(...rawData.filter(v => !isNaN(v) && v !== null));
        const max = Math.max(...rawData.filter(v => !isNaN(v) && v !== null));
        const range = max - min;
        return range === 0 ? rawData.map(() => 0) : rawData.map(val => (val - min) / range);

      case 'detrend':
        // Remove linear trend using least squares
        const n = rawData.length;
        const sumX = (n * (n - 1)) / 2; // sum of 0,1,2,...,n-1
        const sumY = rawData.reduce((acc, val) => acc + val, 0);
        const sumXY = rawData.reduce((acc, val, idx) => acc + idx * val, 0);
        const sumX2 = (n * (n - 1) * (2 * n - 1)) / 6; // sum of 0²,1²,2²,...,(n-1)²

        const slope = (n * sumXY - sumX * sumY) / (n * sumX2 - sumX * sumX);
        const intercept = (sumY - slope * sumX) / n;

        return rawData.map((val, idx) => val - (slope * idx + intercept));

      case 'raw':
      default:
        return rawData;
    }
  }, [preprocessMode]);

  // R012: Handler to generate plot with dimension selection
  const handleGeneratePlot = useCallback(() => {
    if (selectedPlotColumns.length === 0) return;

    setIsGeneratingPlot(true);
    startTransition(() => {
      setColumnsToPlot(selectedPlotColumns);
      setPreprocessModeToPlot(preprocessMode);
      setDimensionsToPlot({ ...columnDimensions }); // Capture current dimension selection
      // Use setTimeout to ensure the state update happens asynchronously
      setTimeout(() => setIsGeneratingPlot(false), 0);
    });
  }, [selectedPlotColumns, preprocessMode, columnDimensions]);

  // R012: Prepare time-series data with dimension selection
  const { timeSeriesData, labels } = useMemo(() => {
    if (!data.length || columnsToPlot.length === 0) return { timeSeriesData: [], labels: [] };

    const plotLabels = ['Frame'];
    const allRawDataPoints: Array<Array<Array<number>>> = []; // [column][row][dimension]

    // Process each selected column
    for (const columnName of columnsToPlot) {
      const sampleValue = data[0]?.[columnName];
      const preprocessLabel = preprocessModeToPlot !== 'raw' ? `${preprocessModeToPlot}(${columnName})` : columnName;

      // R012: Get dimension selection for this column (default to 'all')
      const selectedDims = dimensionsToPlot[columnName] || 'all';

      // Determine labels based on data type and dimension selection
      if (Array.isArray(sampleValue)) {
        // R012: For arrays, create series labels based on selected dimensions
        const dimensionsToInclude = selectedDims === 'all'
          ? Array.from({ length: sampleValue.length }, (_, i) => i)
          : selectedDims;

        for (const i of dimensionsToInclude) {
          plotLabels.push(`${preprocessLabel}[${i}]`);
        }
      } else {
        plotLabels.push(preprocessLabel);
      }

      // R012: Extract raw numerical data for this column, filtering by selected dimensions
      const columnRawDataPoints: Array<Array<number>> = [];

      for (let i = 0; i < data.length; i++) {
        const row = data[i];
        if (columnName && row[columnName] !== undefined) {
          const value = row[columnName];
          if (Array.isArray(value)) {
            const arrayValues = value.map((v) => Number(v)).filter(v => !isNaN(v));

            // R012: Filter dimensions based on selection
            const dimensionsToInclude = selectedDims === 'all'
              ? Array.from({ length: arrayValues.length }, (_, i) => i)
              : selectedDims;

            const filteredValues = dimensionsToInclude.map(dimIdx => arrayValues[dimIdx] || 0);
            columnRawDataPoints.push(filteredValues);
          } else {
            const numValue = Number(value);
            columnRawDataPoints.push(isNaN(numValue) ? [] : [numValue]);
          }
        } else {
          columnRawDataPoints.push([]);
        }
      }
      allRawDataPoints.push(columnRawDataPoints);
    }

    // Apply preprocessing to each dimension of each column separately
    const allProcessedData: Array<Array<number>> = []; // [series][row]

    for (const columnRawDataPoints of allRawDataPoints) {
      if (columnRawDataPoints.length > 0 && columnRawDataPoints[0].length > 0) {
        const numDimensions = columnRawDataPoints[0].length;

        for (let dim = 0; dim < numDimensions; dim++) {
          const dimensionData = columnRawDataPoints.map(point => point[dim] || 0);
          const processed = preprocessData(dimensionData);
          allProcessedData.push(processed);
        }
      }
    }

    // Reconstruct plot data format with relative frame numbers
    const plotData: Array<Array<number | null>> = [];
    for (let i = 0; i < data.length; i++) {
      const relativeFrameNumber = i;
      const processedValues = allProcessedData.map(seriesData => seriesData[i]);
      plotData.push([relativeFrameNumber, ...processedValues]);
    }

    return { timeSeriesData: plotData, labels: plotLabels };
  }, [data, columnsToPlot, preprocessModeToPlot, preprocessData, dimensionsToPlot]);

  // Clear generating state when plot data is ready
  useEffect(() => {
    if (isGeneratingPlot && !isPending && timeSeriesData.length > 0) {
      setIsGeneratingPlot(false);
    }
  }, [isGeneratingPlot, isPending, timeSeriesData.length]);

  // R013: Handler for dimension selection changes
  const handleDimensionChange = useCallback((column: string, dims: number[] | 'all') => {
    setColumnDimensions(prev => ({
      ...prev,
      [column]: dims,
    }));
  }, []);

  // R007-R009, R013: Redesigned plot container with dimension selectors
  const renderPlotColumnSelector = () => {
    // R013: Get multi-dimensional columns that are selected
    const multiDimColumns = columnInfoList.filter(col =>
      selectedPlotColumns.includes(col.name) &&
      col.dimensionCount &&
      col.dimensionCount > 1
    );

    return (
      <div className="mb-4">
        {/* R007: CSS Grid layout - Column Selector (left) | Plot Header + Controls (right) */}
        <div className="grid grid-cols-1 lg:grid-cols-[320px_1fr] gap-4 items-start">
          {/* Column Selector - Fixed width on desktop, full width on mobile */}
          <div className="h-96">
            <DataColumnSelector
              availableColumns={columnInfoList}
              selectedColumns={selectedPlotColumns}
              onSelectionChange={setSelectedPlotColumns}
              maxSelection={20}
            />
          </div>

          {/* R008: Plot Controls Section - Separated from chart area */}
          <div className="flex flex-col gap-4">
            <div className="bg-white rounded-lg border border-gray-200 p-4">
              <h4 className="text-sm font-medium text-gray-900 mb-3">Plot Controls</h4>
              {/* R009: Responsive button layout with flex-wrap */}
              <div className="flex flex-wrap gap-2 items-center">
                <button
                  onClick={handleGeneratePlot}
                  disabled={isGeneratingPlot || isPending || selectedPlotColumns.length === 0}
                  className={`flex-1 min-w-[200px] sm:flex-initial px-4 py-2 text-sm font-medium rounded transition-colors ${
                    isGeneratingPlot || isPending || selectedPlotColumns.length === 0
                      ? 'bg-blue-300 text-blue-700 cursor-not-allowed'
                      : 'bg-blue-600 text-white hover:bg-blue-700'
                  }`}
                >
                  {isGeneratingPlot || isPending ? 'Generating...' : `Plot ${selectedPlotColumns.length} Column${selectedPlotColumns.length !== 1 ? 's' : ''}`}
                </button>
                {selectedPlotColumns.length > 0 && (
                  <span className="text-xs text-gray-600 flex-shrink-0">
                    {selectedPlotColumns.length} column{selectedPlotColumns.length !== 1 ? 's' : ''} selected
                  </span>
                )}
              </div>
            </div>

            {/* R013: Dimension Selectors - Show for multi-dimensional selected columns */}
            {multiDimColumns.length > 0 && (
              <div className="bg-white rounded-lg border border-gray-200 p-4">
                <h4 className="text-sm font-medium text-gray-900 mb-3">Dimension Selection</h4>
                <p className="text-xs text-gray-500 mb-3">
                  Select which dimensions to plot for multi-dimensional columns (default: all)
                </p>
                <div className="space-y-4">
                  {multiDimColumns.map(col => (
                    <DimensionSelector
                      key={col.name}
                      column={col.name}
                      dimensionCount={col.dimensionCount || 1}
                      selectedDimensions={columnDimensions[col.name] || 'all'}
                      onDimensionChange={handleDimensionChange}
                    />
                  ))}
                </div>
              </div>
            )}

            {availableFeatureColumns.length === 0 && (
              <div className="text-sm text-gray-500 italic p-4 bg-gray-50 rounded border border-gray-200">
                No feature columns available for plotting
              </div>
            )}
          </div>
        </div>
      </div>
    );
  };

  // R008-R009: Preprocessing controls separated from chart area with responsive layout
  const renderPreprocessingSelector = () => (
    <div className="mb-4">
      <div className="bg-white rounded-lg border border-gray-200 p-4">
        <h4 className="text-sm font-medium text-gray-900 mb-3">Data Preprocessing</h4>
        {/* R009: Responsive button layout with flex-wrap for mobile stacking */}
        <div className="flex flex-wrap gap-2">
          {([
            { mode: 'raw', label: 'Raw', desc: 'Original values' },
            { mode: 'diff', label: 'Diff', desc: 'First difference (changes)' },
            { mode: 'normalize', label: 'Normalize', desc: 'Scale to [0,1]' },
            { mode: 'detrend', label: 'Detrend', desc: 'Remove linear trend' }
          ] as const).map(({ mode, label, desc }) => (
            <button
              key={mode}
              onClick={() => setPreprocessMode(mode)}
              title={desc}
              className={`px-3 py-2 text-xs rounded border transition-colors ${
                preprocessMode === mode
                  ? 'bg-blue-100 border-blue-300 text-blue-800'
                  : 'bg-gray-100 border-gray-300 text-gray-700 hover:bg-gray-200'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        <div className="text-xs text-gray-500 mt-2">
          {preprocessMode === 'raw' && 'Showing original values'}
          {preprocessMode === 'diff' && 'Showing frame-to-frame changes (great for detecting motion)'}
          {preprocessMode === 'normalize' && 'Values scaled between 0 and 1 (good for comparing different scales)'}
          {preprocessMode === 'detrend' && 'Linear trend removed (highlights deviations from trend)'}
        </div>
      </div>
    </div>
  );


  // R004: Removed renderViewModeSelector - no longer needed

  const renderTimePlot = () => {
    // Show loading state
    if (isGeneratingPlot || isPending) {
      return (
        <div className="text-center text-gray-500 py-8">
          <div className="inline-block animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600 mb-2"></div>
          <div>Generating plot...</div>
        </div>
      );
    }

    if (columnsToPlot.length === 0 || !data.length) {
      return (
        <div className="text-center text-gray-500 py-8">
          {columnsToPlot.length === 0 ? 'Select columns and click "Plot" to visualize data' : 'No data available for plotting'}
        </div>
      );
    }

    if (timeSeriesData.length === 0) {
      return (
        <div className="text-center text-gray-500 py-8">
          No valid data points for selected columns
        </div>
      );
    }

    const plotTitle = columnsToPlot.length === 1
      ? (preprocessModeToPlot !== 'raw' ? `${preprocessModeToPlot}(${columnsToPlot[0]})` : columnsToPlot[0])
      : `${columnsToPlot.length} columns`;

    // R008: Chart area clearly separated from controls with dedicated container
    return (
      <div className="border border-gray-300 rounded bg-white">
        <div className="bg-gray-50 px-4 py-3 border-b">
          <span className="text-sm font-medium text-gray-900">
            Time Series: {plotTitle} vs Frame Number
          </span>
          <span className="text-xs text-gray-500 ml-2">
            ({timeSeriesData.length} data points, {labels.length - 1} series)
          </span>
        </div>
        <div className="p-4">
          <TimeSeriesPlot
            data={timeSeriesData}
            labels={labels}
            selectedPlotColumns={columnsToPlot}
          />
        </div>
      </div>
    );
  };

  // R005: Removed renderTable function - table view no longer supported


  if (loading) {
    return (
      <div className="p-4">
        <div className="text-center">
          <div className="text-sm text-gray-600 mb-2">Loading parquet data...</div>
          <div className="w-full bg-gray-200 rounded-full h-2">
            <div
              className="bg-blue-600 h-2 rounded-full transition-all duration-300"
              style={{ width: `${progress}%` }}
            />
          </div>
          <div className="text-xs text-gray-500 mt-1">{progress}%</div>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-4 bg-red-50 border border-red-200 rounded">
        <div className="text-red-800 text-sm">Error: {error}</div>
      </div>
    );
  }

  if (!metadata) {
    return (
      <div className="p-4 text-center text-gray-500">
        No parquet data available
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {/* Data Info */}
      <div className="bg-gray-50 p-3 rounded">
        <div className="grid grid-cols-2 gap-4 text-xs">
          <div>
            <span className="font-medium">Total Rows:</span> {metadata.numRows.toLocaleString()}
          </div>
          <div>
            <span className="font-medium">Columns:</span> {metadata.columns.length}
          </div>
          <div>
            <span className="font-medium">Row Groups:</span> {metadata.rowGroups}
          </div>
          <div>
            <span className="font-medium">Loaded Data:</span> {data.length} rows
          </div>
          <div>
            <span className="font-medium">Frame Range:</span> {effectiveStartFrame}-{effectiveEndFrameValue}
          </div>
          <div>
            <span className="font-medium">Effective Frames:</span> {totalFrames}
          </div>
        </div>
      </div>

      {/* Plot Column Selector */}
      {renderPlotColumnSelector()}

      {/* Preprocessing Selector */}
      {renderPreprocessingSelector()}

      {/* Data Visualization - R004-R006: Only plot view remains */}
      {renderTimePlot()}
    </div>
  );
}
