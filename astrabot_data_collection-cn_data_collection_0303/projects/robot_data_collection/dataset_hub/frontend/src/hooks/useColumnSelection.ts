/**
 * Column Selection Hook
 * Feature: 001-responsive-dataset-view
 * User Story 2: Interactive Data Selection
 * Implements: T033 - Column selection state management with sessionStorage persistence
 */

'use client';

import { useState, useEffect, useCallback, useMemo } from 'react';
import type { ColumnInfo } from '@/types/charts';

const MAX_COLUMN_SELECTION = 20;
const SESSION_STORAGE_KEY = 'dataset-column-selection';
const STORAGE_EXPIRY_MS = 24 * 60 * 60 * 1000; // 24 hours

interface StoredColumnSelection {
  selectedColumns: string[];
  lastModified: number;
}

export interface UseColumnSelectionReturn {
  // State
  availableColumns: ColumnInfo[];
  selectedColumns: string[];
  filteredColumns: ColumnInfo[];
  searchQuery: string;
  selectedCount: number;
  isAtMaxSelection: boolean;

  // Actions
  toggleColumn: (columnName: string) => void;
  selectAll: () => void;
  clearAll: () => void;
  setSelection: (columnNames: string[]) => void;
  setSearchQuery: (query: string) => void;

  // Utilities
  isColumnSelected: (columnName: string) => boolean;
}

/**
 * Custom hook for managing column selection state
 *
 * Features:
 * - State management for selected columns
 * - Validation: 1-20 columns max
 * - SessionStorage persistence (24h expiry)
 * - Search/filter functionality
 * - Selection helpers (select all, clear all, toggle)
 *
 * @param availableColumns - List of columns available for selection
 * @param initialSelection - Optional initial selection
 * @returns Column selection state and actions
 *
 * @example
 * ```tsx
 * const {
 *   selectedColumns,
 *   toggleColumn,
 *   selectAll,
 *   clearAll,
 *   isAtMaxSelection
 * } = useColumnSelection(columns);
 * ```
 */
export function useColumnSelection(
  availableColumns: ColumnInfo[],
  initialSelection?: string[]
): UseColumnSelectionReturn {
  // Initialize selection from sessionStorage or initial selection
  const [selectedColumns, setSelectedColumns] = useState<string[]>(() => {
    // Try to restore from sessionStorage
    if (typeof window !== 'undefined') {
      try {
        const stored = sessionStorage.getItem(SESSION_STORAGE_KEY);
        if (stored) {
          const parsed: StoredColumnSelection = JSON.parse(stored);

          // Check if data is not stale
          if (Date.now() - parsed.lastModified < STORAGE_EXPIRY_MS) {
            // Filter out invalid columns
            const validColumns = parsed.selectedColumns.filter(colName =>
              availableColumns.some(col => col.name === colName)
            );
            if (validColumns.length > 0) {
              return validColumns;
            }
          }
        }
      } catch (error) {
        console.warn('Failed to restore column selection from sessionStorage:', error);
      }
    }

    // Fall back to initial selection or empty
    return initialSelection || [];
  });

  const [searchQuery, setSearchQuery] = useState('');

  // Persist to sessionStorage whenever selection changes
  useEffect(() => {
    if (typeof window === 'undefined') return;

    const data: StoredColumnSelection = {
      selectedColumns,
      lastModified: Date.now(),
    };

    try {
      sessionStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(data));
    } catch (error) {
      console.warn('Failed to save column selection to sessionStorage:', error);
    }
  }, [selectedColumns]);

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

  // Computed values
  const selectedCount = selectedColumns.length;
  const isAtMaxSelection = selectedCount >= MAX_COLUMN_SELECTION;

  // Toggle column selection
  const toggleColumn = useCallback((columnName: string) => {
    setSelectedColumns(prev => {
      const isCurrentlySelected = prev.includes(columnName);

      if (isCurrentlySelected) {
        // Allow deselecting
        return prev.filter(name => name !== columnName);
      } else {
        // Only allow selecting if not at max
        if (prev.length >= MAX_COLUMN_SELECTION) {
          console.warn(`Maximum ${MAX_COLUMN_SELECTION} columns can be selected`);
          return prev;
        }
        return [...prev, columnName];
      }
    });
  }, []);

  // Select all columns (up to max)
  const selectAll = useCallback(() => {
    const allColumnNames = availableColumns.map(col => col.name);
    const limitedSelection = allColumnNames.slice(0, MAX_COLUMN_SELECTION);
    setSelectedColumns(limitedSelection);
  }, [availableColumns]);

  // Clear all selections
  const clearAll = useCallback(() => {
    setSelectedColumns([]);
  }, []);

  // Set selection directly (with validation)
  const setSelection = useCallback((columnNames: string[]) => {
    // Validate columns exist
    const validColumns = columnNames.filter(name =>
      availableColumns.some(col => col.name === name)
    );

    // Enforce max limit
    const limitedSelection = validColumns.slice(0, MAX_COLUMN_SELECTION);

    setSelectedColumns(limitedSelection);
  }, [availableColumns]);

  // Check if column is selected
  const isColumnSelected = useCallback((columnName: string) => {
    return selectedColumns.includes(columnName);
  }, [selectedColumns]);

  return {
    availableColumns,
    selectedColumns,
    filteredColumns,
    searchQuery,
    selectedCount,
    isAtMaxSelection,
    toggleColumn,
    selectAll,
    clearAll,
    setSelection,
    setSearchQuery,
    isColumnSelected,
  };
}
