/**
 * Data Column Selector Component
 * Feature: 001-responsive-dataset-view
 * User Story 2: Interactive Data Selection
 * Implements: T034 - Column selection UI with search, grouping, and bulk actions
 */

'use client';

import React, { useState, useMemo } from 'react';
import type { ColumnInfo } from '@/types/charts';
import { MagnifyingGlassIcon, CheckIcon, XMarkIcon } from '@heroicons/react/24/outline';
import { ChevronDownIcon, ChevronRightIcon } from '@heroicons/react/20/solid';

export interface DataColumnSelectorProps {
  /**
   * Available columns to select from
   */
  availableColumns: ColumnInfo[];

  /**
   * Currently selected column names
   */
  selectedColumns: string[];

  /**
   * Callback when selection changes
   */
  onSelectionChange: (selectedColumns: string[]) => void;

  /**
   * Maximum number of columns that can be selected
   * @default 20
   */
  maxSelection?: number;

  /**
   * Enable search/filter functionality
   * @default true
   */
  enableSearch?: boolean;

  /**
   * Enable category grouping
   * @default true
   */
  enableGrouping?: boolean;
}

/**
 * Column selector component with search, grouping, and bulk actions
 *
 * Features:
 * - Checkbox list for column selection
 * - Search/filter with debouncing
 * - Category-based grouping with collapse/expand
 * - Select All / Clear All buttons
 * - Selected count badge
 * - Maximum selection enforcement (default: 20)
 *
 * @example
 * ```tsx
 * <DataColumnSelector
 *   availableColumns={columns}
 *   selectedColumns={selected}
 *   onSelectionChange={setSelected}
 * />
 * ```
 */
export default function DataColumnSelector({
  availableColumns,
  selectedColumns,
  onSelectionChange,
  maxSelection = 20,
  enableSearch = true,
  enableGrouping = true,
}: DataColumnSelectorProps): React.ReactElement {
  const [searchQuery, setSearchQuery] = useState('');
  const [collapsedCategories, setCollapsedCategories] = useState<Set<string>>(new Set());

  // Filter columns based on search query
  const filteredColumns = useMemo(() => {
    if (!searchQuery.trim()) {
      return availableColumns;
    }

    const query = searchQuery.toLowerCase();
    return availableColumns.filter(col =>
      col.name.toLowerCase().includes(query) ||
      col.displayName.toLowerCase().includes(query) ||
      (col.category && col.category.toLowerCase().includes(query))
    );
  }, [availableColumns, searchQuery]);

  // Group columns by category
  const groupedColumns = useMemo(() => {
    if (!enableGrouping) {
      return { 'All Columns': filteredColumns };
    }

    const groups: Record<string, ColumnInfo[]> = {};

    filteredColumns.forEach(col => {
      const category = col.category || 'Uncategorized';
      if (!groups[category]) {
        groups[category] = [];
      }
      groups[category].push(col);
    });

    return groups;
  }, [filteredColumns, enableGrouping]);

  // Toggle column selection
  const handleToggleColumn = (columnName: string) => {
    const isSelected = selectedColumns.includes(columnName);

    if (isSelected) {
      // Deselect
      onSelectionChange(selectedColumns.filter(name => name !== columnName));
    } else {
      // Select (if not at max)
      if (selectedColumns.length >= maxSelection) {
        return; // Already at max
      }
      onSelectionChange([...selectedColumns, columnName]);
    }
  };

  // Select all visible columns
  const handleSelectAll = () => {
    const allVisibleNames = filteredColumns.map(col => col.name);
    const combined = [...new Set([...selectedColumns, ...allVisibleNames])];
    const limited = combined.slice(0, maxSelection);
    onSelectionChange(limited);
  };

  // Clear all selections
  const handleClearAll = () => {
    onSelectionChange([]);
  };

  // Toggle category collapse state
  const toggleCategoryCollapse = (category: string) => {
    setCollapsedCategories(prev => {
      const newSet = new Set(prev);
      if (newSet.has(category)) {
        newSet.delete(category);
      } else {
        newSet.add(category);
      }
      return newSet;
    });
  };

  const selectedCount = selectedColumns.length;
  const isAtMax = selectedCount >= maxSelection;
  const isSelectAllDisabled = isAtMax && filteredColumns.some(col => !selectedColumns.includes(col.name));

  return (
    <div className="flex flex-col h-full bg-white rounded-lg border border-gray-200">
      {/* Header */}
      <div className="p-3 border-b border-gray-200">
        <div className="flex items-center justify-between mb-2">
          <h3 className="text-sm font-semibold text-gray-900">Select Columns</h3>
          <div className="flex items-center gap-1">
            {selectedCount >= maxSelection - 2 ? (
              <span className="text-xs font-medium text-orange-600">
                {selectedCount} / {maxSelection}
              </span>
            ) : (
              <span className="text-xs font-medium text-gray-600">
                {selectedCount} selected
              </span>
            )}
          </div>
        </div>

        {/* Search Input */}
        {enableSearch && (
          <div className="relative">
            <MagnifyingGlassIcon className="absolute left-2 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-400" />
            <input
              type="text"
              placeholder="Search columns..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="w-full pl-8 pr-3 py-1.5 text-sm border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent"
            />
          </div>
        )}

        {/* Bulk Action Buttons */}
        <div className="flex gap-2 mt-2">
          <button
            onClick={handleSelectAll}
            disabled={isSelectAllDisabled}
            className={`flex-1 px-2 py-1 text-xs rounded-md transition-colors ${
              isSelectAllDisabled
                ? 'bg-gray-100 text-gray-400 cursor-not-allowed'
                : 'bg-blue-50 text-blue-700 hover:bg-blue-100'
            }`}
            aria-label="Select All"
          >
            <CheckIcon className="w-3 h-3 inline mr-1" />
            Select All
          </button>
          <button
            onClick={handleClearAll}
            disabled={selectedCount === 0}
            className={`flex-1 px-2 py-1 text-xs rounded-md transition-colors ${
              selectedCount === 0
                ? 'bg-gray-100 text-gray-400 cursor-not-allowed'
                : 'bg-gray-50 text-gray-700 hover:bg-gray-100'
            }`}
            aria-label="Clear All"
          >
            <XMarkIcon className="w-3 h-3 inline mr-1" />
            Clear All
          </button>
        </div>
      </div>

      {/* Column List */}
      <div className="flex-1 overflow-y-auto p-2">
        {filteredColumns.length === 0 ? (
          <div className="text-center py-8 text-gray-500 text-sm">
            <p>No columns found</p>
            {searchQuery && (
              <button
                onClick={() => setSearchQuery('')}
                className="mt-2 text-blue-600 hover:text-blue-800 text-xs"
              >
                Clear search
              </button>
            )}
          </div>
        ) : (
          Object.entries(groupedColumns).map(([category, columns]) => {
            const isCollapsed = collapsedCategories.has(category);

            return (
              <div key={category} className="mb-2">
                {/* Category Header (if grouping enabled) */}
                {enableGrouping && (
                  <button
                    onClick={() => toggleCategoryCollapse(category)}
                    className="flex items-center w-full px-2 py-1 text-xs font-medium text-gray-700 hover:bg-gray-50 rounded transition-colors"
                  >
                    {isCollapsed ? (
                      <ChevronRightIcon className="w-4 h-4 mr-1" />
                    ) : (
                      <ChevronDownIcon className="w-4 h-4 mr-1" />
                    )}
                    {category}
                    <span className="ml-auto text-gray-500">({columns.length})</span>
                  </button>
                )}

                {/* Column Checkboxes */}
                <div className={`space-y-0.5 mt-1 ${isCollapsed ? 'invisible h-0 overflow-hidden' : ''}`}>
                  {columns.map(column => {
                    const isSelected = selectedColumns.includes(column.name);
                    const isDisabled = !isSelected && isAtMax;

                    return (
                      <label
                        key={column.name}
                        className={`flex items-center px-2 py-1.5 rounded cursor-pointer transition-colors ${
                          isDisabled
                            ? 'opacity-50 cursor-not-allowed'
                            : 'hover:bg-gray-50'
                        } ${isSelected ? 'bg-blue-50' : ''}`}
                      >
                        <input
                          type="checkbox"
                          checked={isSelected}
                          onChange={() => handleToggleColumn(column.name)}
                          disabled={isDisabled}
                          className="w-4 h-4 text-blue-600 border-gray-300 rounded focus:ring-2 focus:ring-blue-500"
                          aria-label={column.displayName}
                        />
                        <span className="ml-2 text-sm text-gray-900 select-none">
                          {column.displayName}
                        </span>
                      </label>
                    );
                  })}
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
