/**
 * Unit tests for useColumnSelection hook
 * Feature: 001-responsive-dataset-view
 * User Story 2: Interactive Data Selection
 * Test Phase: RED - These tests should FAIL until implementation is complete
 */

import { renderHook, act, waitFor } from '@testing-library/react';
import { useColumnSelection } from '@/hooks/useColumnSelection';
import type { ColumnInfo } from '@/types/charts';

// Mock sessionStorage
const mockSessionStorage = (() => {
  let store: Record<string, string> = {};

  return {
    getItem: (key: string) => store[key] || null,
    setItem: (key: string, value: string) => {
      store[key] = value;
    },
    removeItem: (key: string) => {
      delete store[key];
    },
    clear: () => {
      store = {};
    },
  };
})();

Object.defineProperty(window, 'sessionStorage', {
  value: mockSessionStorage,
  writable: true,
});

describe('useColumnSelection', () => {
  const mockColumns: ColumnInfo[] = [
    { name: 'timestamp', displayName: 'Timestamp', type: 'numeric', category: 'Time' },
    { name: 'joint_position_1', displayName: 'Joint Position 1', type: 'numeric', category: 'Joints' },
    { name: 'joint_position_2', displayName: 'Joint Position 2', type: 'numeric', category: 'Joints' },
    { name: 'velocity_x', displayName: 'Velocity X', type: 'numeric', category: 'Velocity' },
    { name: 'velocity_y', displayName: 'Velocity Y', type: 'numeric', category: 'Velocity' },
  ];

  beforeEach(() => {
    sessionStorage.clear();
    jest.clearAllMocks();
  });

  describe('State Management', () => {
    it('should initialize with empty selection by default', () => {
      const { result } = renderHook(() => useColumnSelection(mockColumns));

      expect(result.current.selectedColumns).toEqual([]);
      expect(result.current.availableColumns).toEqual(mockColumns);
    });

    it('should initialize with provided initial selection', () => {
      const initialSelection = ['timestamp', 'velocity_x'];

      const { result } = renderHook(() =>
        useColumnSelection(mockColumns, initialSelection)
      );

      expect(result.current.selectedColumns).toEqual(initialSelection);
    });

    it('should toggle column selection', () => {
      const { result } = renderHook(() => useColumnSelection(mockColumns));

      // Select a column
      act(() => {
        result.current.toggleColumn('timestamp');
      });

      expect(result.current.selectedColumns).toEqual(['timestamp']);

      // Deselect the column
      act(() => {
        result.current.toggleColumn('timestamp');
      });

      expect(result.current.selectedColumns).toEqual([]);
    });

    it('should select all columns', () => {
      const { result } = renderHook(() => useColumnSelection(mockColumns));

      act(() => {
        result.current.selectAll();
      });

      const allColumnNames = mockColumns.map(col => col.name);
      expect(result.current.selectedColumns).toEqual(allColumnNames);
    });

    it('should clear all selections', () => {
      const { result } = renderHook(() =>
        useColumnSelection(mockColumns, ['timestamp', 'velocity_x'])
      );

      act(() => {
        result.current.clearAll();
      });

      expect(result.current.selectedColumns).toEqual([]);
    });

    it('should set selection directly', () => {
      const { result } = renderHook(() => useColumnSelection(mockColumns));

      act(() => {
        result.current.setSelection(['timestamp', 'joint_position_1', 'velocity_x']);
      });

      expect(result.current.selectedColumns).toEqual(['timestamp', 'joint_position_1', 'velocity_x']);
    });
  });

  describe('Selection Validation (1-20 columns)', () => {
    it('should allow selecting up to 20 columns', () => {
      // Create 25 columns
      const manyColumns: ColumnInfo[] = Array.from({ length: 25 }, (_, i) => ({
        name: `column_${i}`,
        displayName: `Column ${i}`,
        type: 'numeric',
        category: 'Test',
      }));

      const { result } = renderHook(() => useColumnSelection(manyColumns));

      // Select 20 columns
      act(() => {
        const first20 = manyColumns.slice(0, 20).map(col => col.name);
        result.current.setSelection(first20);
      });

      expect(result.current.selectedColumns).toHaveLength(20);
    });

    it('should prevent selecting more than 20 columns', () => {
      const manyColumns: ColumnInfo[] = Array.from({ length: 25 }, (_, i) => ({
        name: `column_${i}`,
        displayName: `Column ${i}`,
        type: 'numeric',
        category: 'Test',
      }));

      const { result } = renderHook(() => useColumnSelection(manyColumns));

      // Try to select 21 columns
      act(() => {
        const first21 = manyColumns.slice(0, 21).map(col => col.name);
        result.current.setSelection(first21);
      });

      // Should only select first 20
      expect(result.current.selectedColumns).toHaveLength(20);
    });

    it('should prevent toggling on a new column when 20 are already selected', () => {
      const manyColumns: ColumnInfo[] = Array.from({ length: 25 }, (_, i) => ({
        name: `column_${i}`,
        displayName: `Column ${i}`,
        type: 'numeric',
        category: 'Test',
      }));

      const first20 = manyColumns.slice(0, 20).map(col => col.name);

      const { result } = renderHook(() => useColumnSelection(manyColumns, first20));

      // Try to toggle on column_20 (21st column)
      act(() => {
        result.current.toggleColumn('column_20');
      });

      // Should still be 20 columns, not 21
      expect(result.current.selectedColumns).toHaveLength(20);
      expect(result.current.selectedColumns).not.toContain('column_20');
    });

    it('should allow toggling off a column even when 20 are selected', () => {
      const manyColumns: ColumnInfo[] = Array.from({ length: 25 }, (_, i) => ({
        name: `column_${i}`,
        displayName: `Column ${i}`,
        type: 'numeric',
        category: 'Test',
      }));

      const first20 = manyColumns.slice(0, 20).map(col => col.name);

      const { result } = renderHook(() => useColumnSelection(manyColumns, first20));

      // Toggle off column_0
      act(() => {
        result.current.toggleColumn('column_0');
      });

      expect(result.current.selectedColumns).toHaveLength(19);
      expect(result.current.selectedColumns).not.toContain('column_0');
    });

    it('should provide isAtMaxSelection flag', () => {
      const manyColumns: ColumnInfo[] = Array.from({ length: 25 }, (_, i) => ({
        name: `column_${i}`,
        displayName: `Column ${i}`,
        type: 'numeric',
        category: 'Test',
      }));

      const { result } = renderHook(() => useColumnSelection(manyColumns));

      expect(result.current.isAtMaxSelection).toBe(false);

      // Select 20 columns
      act(() => {
        const first20 = manyColumns.slice(0, 20).map(col => col.name);
        result.current.setSelection(first20);
      });

      expect(result.current.isAtMaxSelection).toBe(true);
    });
  });

  describe('SessionStorage Persistence', () => {
    it('should save selection to sessionStorage', async () => {
      const { result } = renderHook(() => useColumnSelection(mockColumns, ['timestamp']));

      act(() => {
        result.current.toggleColumn('velocity_x');
      });

      // Wait for persistence (debounced)
      await waitFor(() => {
        const stored = sessionStorage.getItem('dataset-column-selection');
        expect(stored).toBeTruthy();

        const parsed = JSON.parse(stored!);
        expect(parsed.selectedColumns).toContain('timestamp');
        expect(parsed.selectedColumns).toContain('velocity_x');
      });
    });

    it('should restore selection from sessionStorage on mount', () => {
      // Pre-populate sessionStorage
      const savedSelection = {
        selectedColumns: ['timestamp', 'joint_position_1'],
        lastModified: Date.now(),
      };
      sessionStorage.setItem('dataset-column-selection', JSON.stringify(savedSelection));

      const { result } = renderHook(() => useColumnSelection(mockColumns));

      expect(result.current.selectedColumns).toEqual(['timestamp', 'joint_position_1']);
    });

    it('should filter out invalid columns when restoring from sessionStorage', () => {
      // Save selection with some invalid columns
      const savedSelection = {
        selectedColumns: ['timestamp', 'invalid_column', 'velocity_x'],
        lastModified: Date.now(),
      };
      sessionStorage.setItem('dataset-column-selection', JSON.stringify(savedSelection));

      const { result } = renderHook(() => useColumnSelection(mockColumns));

      // Should only restore valid columns
      expect(result.current.selectedColumns).toEqual(['timestamp', 'velocity_x']);
      expect(result.current.selectedColumns).not.toContain('invalid_column');
    });

    it('should ignore stale sessionStorage data (>24 hours old)', () => {
      const oneDayAgo = Date.now() - (25 * 60 * 60 * 1000); // 25 hours ago

      const savedSelection = {
        selectedColumns: ['timestamp', 'velocity_x'],
        lastModified: oneDayAgo,
      };
      sessionStorage.setItem('dataset-column-selection', JSON.stringify(savedSelection));

      const { result } = renderHook(() => useColumnSelection(mockColumns));

      // Should start with empty selection due to stale data
      expect(result.current.selectedColumns).toEqual([]);
    });
  });

  describe('Search Query', () => {
    it('should filter available columns by search query', () => {
      const { result } = renderHook(() => useColumnSelection(mockColumns));

      act(() => {
        result.current.setSearchQuery('velocity');
      });

      expect(result.current.searchQuery).toBe('velocity');
      expect(result.current.filteredColumns).toHaveLength(2);
      expect(result.current.filteredColumns.map(c => c.name)).toEqual(['velocity_x', 'velocity_y']);
    });

    it('should be case-insensitive when filtering', () => {
      const { result } = renderHook(() => useColumnSelection(mockColumns));

      act(() => {
        result.current.setSearchQuery('JOINT');
      });

      expect(result.current.filteredColumns).toHaveLength(2);
      expect(result.current.filteredColumns.map(c => c.name)).toEqual(['joint_position_1', 'joint_position_2']);
    });

    it('should return all columns when search query is empty', () => {
      const { result } = renderHook(() => useColumnSelection(mockColumns));

      act(() => {
        result.current.setSearchQuery('velocity');
      });

      expect(result.current.filteredColumns).toHaveLength(2);

      act(() => {
        result.current.setSearchQuery('');
      });

      expect(result.current.filteredColumns).toHaveLength(mockColumns.length);
    });
  });

  describe('Utility Functions', () => {
    it('should provide isColumnSelected helper', () => {
      const { result } = renderHook(() =>
        useColumnSelection(mockColumns, ['timestamp', 'velocity_x'])
      );

      expect(result.current.isColumnSelected('timestamp')).toBe(true);
      expect(result.current.isColumnSelected('velocity_x')).toBe(true);
      expect(result.current.isColumnSelected('joint_position_1')).toBe(false);
    });

    it('should provide selectedCount', () => {
      const { result } = renderHook(() =>
        useColumnSelection(mockColumns, ['timestamp', 'velocity_x', 'joint_position_1'])
      );

      expect(result.current.selectedCount).toBe(3);
    });
  });
});
