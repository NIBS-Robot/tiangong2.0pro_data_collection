/**
 * DimensionSelector component
 * Feature: 001-responsive-dataset-view
 * R011: Fine-grained dimension selection for multi-dimensional columns
 */

'use client';

import React, { useMemo, useCallback } from 'react';

export interface DimensionSelectorProps {
  /**
   * Column name
   */
  column: string;

  /**
   * Number of dimensions in the column
   */
  dimensionCount: number;

  /**
   * Currently selected dimensions ('all' or array of indices)
   */
  selectedDimensions: number[] | 'all';

  /**
   * Callback when dimension selection changes
   */
  onDimensionChange: (column: string, dims: number[] | 'all') => void;

  /**
   * Optional: Compact mode for smaller UI
   */
  compact?: boolean;
}

/**
 * DimensionSelector Component
 *
 * Allows users to select specific dimensions within multi-dimensional columns
 * (e.g., select dimensions 0, 2, 4 from a 6D joint_positions array)
 *
 * @example
 * ```tsx
 * <DimensionSelector
 *   column="joint_positions"
 *   dimensionCount={6}
 *   selectedDimensions="all"
 *   onDimensionChange={(col, dims) => setColumnDimensions({ ...columnDimensions, [col]: dims })}
 * />
 * ```
 */
export default function DimensionSelector({
  column,
  dimensionCount,
  selectedDimensions,
  onDimensionChange,
  compact = false,
}: DimensionSelectorProps): React.ReactElement {
  // Check if all dimensions are selected
  const isAllSelected = useMemo(() => {
    if (selectedDimensions === 'all') return true;
    return selectedDimensions.length === dimensionCount;
  }, [selectedDimensions, dimensionCount]);

  // Convert 'all' to array for easier manipulation
  const selectedArray = useMemo(() => {
    if (selectedDimensions === 'all') {
      return Array.from({ length: dimensionCount }, (_, i) => i);
    }
    return selectedDimensions;
  }, [selectedDimensions, dimensionCount]);

  // Toggle all dimensions
  const handleToggleAll = useCallback(() => {
    if (isAllSelected) {
      // Deselect all
      onDimensionChange(column, []);
    } else {
      // Select all
      onDimensionChange(column, 'all');
    }
  }, [isAllSelected, column, onDimensionChange]);

  // Toggle individual dimension
  const handleToggleDimension = useCallback((dim: number) => {
    const currentArray = selectedDimensions === 'all'
      ? Array.from({ length: dimensionCount }, (_, i) => i)
      : [...selectedDimensions];

    if (currentArray.includes(dim)) {
      // Remove dimension
      const newArray = currentArray.filter(d => d !== dim);
      onDimensionChange(column, newArray);
    } else {
      // Add dimension
      const newArray = [...currentArray, dim].sort((a, b) => a - b);
      // Check if all dimensions are now selected
      if (newArray.length === dimensionCount) {
        onDimensionChange(column, 'all');
      } else {
        onDimensionChange(column, newArray);
      }
    }
  }, [selectedDimensions, dimensionCount, column, onDimensionChange]);

  if (dimensionCount <= 1) {
    // Don't show dimension selector for scalar columns
    return <></>;
  }

  return (
    <div className={`dimension-selector ${compact ? 'text-xs' : 'text-sm'}`}>
      <div className="mb-2">
        <span className="font-medium text-gray-700">
          {column} <span className="text-gray-500">({dimensionCount}D)</span>
        </span>
      </div>

      <div className="flex flex-wrap gap-1">
        {/* All checkbox */}
        <label className="inline-flex items-center cursor-pointer">
          <input
            type="checkbox"
            checked={isAllSelected}
            onChange={handleToggleAll}
            className="w-4 h-4 text-blue-600 border-gray-300 rounded focus:ring-blue-500"
          />
          <span className={`ml-1 ${isAllSelected ? 'font-medium text-blue-700' : 'text-gray-700'}`}>
            All
          </span>
        </label>

        {/* Individual dimension checkboxes */}
        {Array.from({ length: dimensionCount }).map((_, i) => {
          const isSelected = selectedArray.includes(i);
          return (
            <label key={i} className="inline-flex items-center cursor-pointer">
              <input
                type="checkbox"
                checked={isSelected}
                onChange={() => handleToggleDimension(i)}
                className="w-4 h-4 text-blue-600 border-gray-300 rounded focus:ring-blue-500"
              />
              <span className={`ml-1 ${isSelected ? 'font-medium text-gray-900' : 'text-gray-600'}`}>
                {i}
              </span>
            </label>
          );
        })}
      </div>

      {/* Selection summary */}
      <div className="mt-1 text-xs text-gray-500">
        {isAllSelected
          ? `All ${dimensionCount} dimensions selected`
          : `${selectedArray.length} of ${dimensionCount} dimensions selected`}
      </div>
    </div>
  );
}
