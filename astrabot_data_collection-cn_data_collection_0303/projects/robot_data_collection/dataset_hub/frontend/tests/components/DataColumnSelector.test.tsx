/**
 * Component tests for DataColumnSelector
 * Feature: 001-responsive-dataset-view
 * User Story 2: Interactive Data Selection
 * Test Phase: RED - These tests should FAIL until implementation is complete
 */

import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import DataColumnSelector from '@/components/ui/DataColumnSelector';
import type { ColumnInfo } from '@/types/charts';

describe('DataColumnSelector', () => {
  const mockColumns: ColumnInfo[] = [
    { name: 'timestamp', displayName: 'Timestamp', type: 'numeric', category: 'Time' },
    { name: 'joint_position_1', displayName: 'Joint Position 1', type: 'numeric', category: 'Joints' },
    { name: 'joint_position_2', displayName: 'Joint Position 2', type: 'numeric', category: 'Joints' },
    { name: 'velocity_x', displayName: 'Velocity X', type: 'numeric', category: 'Velocity' },
    { name: 'velocity_y', displayName: 'Velocity Y', type: 'numeric', category: 'Velocity' },
    { name: 'velocity_z', displayName: 'Velocity Z', type: 'numeric', category: 'Velocity' },
  ];

  const mockOnSelectionChange = jest.fn();

  beforeEach(() => {
    jest.clearAllMocks();
  });

  describe('Checkbox Toggling', () => {
    it('should toggle column selection when clicking checkbox', async () => {
      const user = userEvent.setup();

      render(
        <DataColumnSelector
          availableColumns={mockColumns}
          selectedColumns={['timestamp']}
          onSelectionChange={mockOnSelectionChange}
        />
      );

      // Find and click the checkbox for joint_position_1
      const checkbox = screen.getByRole('checkbox', { name: /joint position 1/i });
      await user.click(checkbox);

      expect(mockOnSelectionChange).toHaveBeenCalledWith(['timestamp', 'joint_position_1']);
    });

    it('should deselect column when clicking selected checkbox', async () => {
      const user = userEvent.setup();

      render(
        <DataColumnSelector
          availableColumns={mockColumns}
          selectedColumns={['timestamp', 'joint_position_1']}
          onSelectionChange={mockOnSelectionChange}
        />
      );

      // Click to deselect timestamp
      const checkbox = screen.getByRole('checkbox', { name: /timestamp/i });
      await user.click(checkbox);

      expect(mockOnSelectionChange).toHaveBeenCalledWith(['joint_position_1']);
    });

    it('should show checked state for selected columns', () => {
      render(
        <DataColumnSelector
          availableColumns={mockColumns}
          selectedColumns={['timestamp', 'velocity_x']}
          onSelectionChange={mockOnSelectionChange}
        />
      );

      const timestampCheckbox = screen.getByRole('checkbox', { name: /timestamp/i });
      const velocityCheckbox = screen.getByRole('checkbox', { name: /velocity x/i });
      const jointCheckbox = screen.getByRole('checkbox', { name: /joint position 1/i });

      expect(timestampCheckbox).toBeChecked();
      expect(velocityCheckbox).toBeChecked();
      expect(jointCheckbox).not.toBeChecked();
    });
  });

  describe('Search/Filter Functionality', () => {
    it('should filter columns based on search query', async () => {
      const user = userEvent.setup();

      render(
        <DataColumnSelector
          availableColumns={mockColumns}
          selectedColumns={[]}
          onSelectionChange={mockOnSelectionChange}
        />
      );

      const searchInput = screen.getByPlaceholderText(/search columns/i);
      await user.type(searchInput, 'velocity');

      // Wait for debounce (300ms)
      await waitFor(
        () => {
          // Should show velocity columns
          expect(screen.getByRole('checkbox', { name: /velocity x/i })).toBeInTheDocument();
          expect(screen.getByRole('checkbox', { name: /velocity y/i })).toBeInTheDocument();
          expect(screen.getByRole('checkbox', { name: /velocity z/i })).toBeInTheDocument();

          // Should not show joint columns
          expect(screen.queryByRole('checkbox', { name: /joint position 1/i })).not.toBeInTheDocument();
        },
        { timeout: 500 }
      );
    });

    it('should be case-insensitive when searching', async () => {
      const user = userEvent.setup();

      render(
        <DataColumnSelector
          availableColumns={mockColumns}
          selectedColumns={[]}
          onSelectionChange={mockOnSelectionChange}
        />
      );

      const searchInput = screen.getByPlaceholderText(/search columns/i);
      await user.type(searchInput, 'JOINT');

      await waitFor(
        () => {
          expect(screen.getByRole('checkbox', { name: /joint position 1/i })).toBeInTheDocument();
        },
        { timeout: 500 }
      );
    });

    it('should show no results message when search has no matches', async () => {
      const user = userEvent.setup();

      render(
        <DataColumnSelector
          availableColumns={mockColumns}
          selectedColumns={[]}
          onSelectionChange={mockOnSelectionChange}
        />
      );

      const searchInput = screen.getByPlaceholderText(/search columns/i);
      await user.type(searchInput, 'nonexistent');

      await waitFor(
        () => {
          expect(screen.getByText(/no columns found/i)).toBeInTheDocument();
        },
        { timeout: 500 }
      );
    });
  });

  describe('Select All/None Buttons', () => {
    it('should select all columns when clicking "Select All" button', async () => {
      const user = userEvent.setup();

      render(
        <DataColumnSelector
          availableColumns={mockColumns}
          selectedColumns={[]}
          onSelectionChange={mockOnSelectionChange}
        />
      );

      const selectAllButton = screen.getByRole('button', { name: /select all/i });
      await user.click(selectAllButton);

      const allColumnNames = mockColumns.map(col => col.name);
      expect(mockOnSelectionChange).toHaveBeenCalledWith(allColumnNames);
    });

    it('should deselect all columns when clicking "Clear All" button', async () => {
      const user = userEvent.setup();

      render(
        <DataColumnSelector
          availableColumns={mockColumns}
          selectedColumns={['timestamp', 'velocity_x']}
          onSelectionChange={mockOnSelectionChange}
        />
      );

      const clearAllButton = screen.getByRole('button', { name: /clear all/i });
      await user.click(clearAllButton);

      expect(mockOnSelectionChange).toHaveBeenCalledWith([]);
    });

    it('should disable "Select All" when maximum columns selected (20)', async () => {
      // Create 25 columns
      const manyColumns: ColumnInfo[] = Array.from({ length: 25 }, (_, i) => ({
        name: `column_${i}`,
        displayName: `Column ${i}`,
        type: 'numeric',
        category: 'Test',
      }));

      const selectedFirst20 = manyColumns.slice(0, 20).map(col => col.name);

      render(
        <DataColumnSelector
          availableColumns={manyColumns}
          selectedColumns={selectedFirst20}
          onSelectionChange={mockOnSelectionChange}
        />
      );

      const selectAllButton = screen.getByRole('button', { name: /select all/i });
      expect(selectAllButton).toBeDisabled();
    });
  });

  describe('Category Grouping', () => {
    it('should group columns by category', () => {
      render(
        <DataColumnSelector
          availableColumns={mockColumns}
          selectedColumns={[]}
          onSelectionChange={mockOnSelectionChange}
        />
      );

      // Should show category headers
      expect(screen.getByText('Time')).toBeInTheDocument();
      expect(screen.getByText('Joints')).toBeInTheDocument();
      expect(screen.getByText('Velocity')).toBeInTheDocument();
    });

    it('should collapse/expand category groups when clicking header', async () => {
      const user = userEvent.setup();

      render(
        <DataColumnSelector
          availableColumns={mockColumns}
          selectedColumns={[]}
          onSelectionChange={mockOnSelectionChange}
        />
      );

      // Find Velocity category header
      const velocityHeader = screen.getByText('Velocity');
      await user.click(velocityHeader);

      // Velocity columns should be hidden
      expect(screen.queryByRole('checkbox', { name: /velocity x/i })).not.toBeVisible();

      // Click again to expand
      await user.click(velocityHeader);
      expect(screen.getByRole('checkbox', { name: /velocity x/i })).toBeVisible();
    });
  });

  describe('Selected Count Badge', () => {
    it('should display selected count', () => {
      render(
        <DataColumnSelector
          availableColumns={mockColumns}
          selectedColumns={['timestamp', 'velocity_x', 'joint_position_1']}
          onSelectionChange={mockOnSelectionChange}
        />
      );

      expect(screen.getByText(/3 selected/i)).toBeInTheDocument();
    });

    it('should update count when selection changes', async () => {
      const user = userEvent.setup();
      const { rerender } = render(
        <DataColumnSelector
          availableColumns={mockColumns}
          selectedColumns={['timestamp']}
          onSelectionChange={mockOnSelectionChange}
        />
      );

      expect(screen.getByText(/1 selected/i)).toBeInTheDocument();

      // Simulate parent updating selectedColumns
      rerender(
        <DataColumnSelector
          availableColumns={mockColumns}
          selectedColumns={['timestamp', 'velocity_x']}
          onSelectionChange={mockOnSelectionChange}
        />
      );

      expect(screen.getByText(/2 selected/i)).toBeInTheDocument();
    });

    it('should show warning when approaching max selection (20)', () => {
      const selected18 = mockColumns.slice(0, Math.min(18, mockColumns.length)).map(col => col.name);

      // Add more columns to test
      const manyColumns: ColumnInfo[] = Array.from({ length: 25 }, (_, i) => ({
        name: `column_${i}`,
        displayName: `Column ${i}`,
        type: 'numeric',
        category: 'Test',
      }));

      render(
        <DataColumnSelector
          availableColumns={manyColumns}
          selectedColumns={selected18}
          onSelectionChange={mockOnSelectionChange}
        />
      );

      expect(screen.getByText(/18 \/ 20/i)).toBeInTheDocument();
    });
  });
});
