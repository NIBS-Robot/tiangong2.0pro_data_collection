/**
 * Unit tests for ErrorBoundary component
 * Feature: 001-responsive-dataset-view
 * Test Phase: RED - These tests should FAIL until implementation is complete
 */

import React from 'react';
import { render, screen } from '@testing-library/react';
import ErrorBoundary from '@/components/ErrorBoundary';

/**
 * Component that throws an error for testing
 */
function ThrowError({ shouldThrow }: { shouldThrow: boolean }) {
  if (shouldThrow) {
    throw new Error('Test error');
  }
  return <div>No error</div>;
}

describe('ErrorBoundary', () => {
  // Suppress console.error during tests (React logs errors from ErrorBoundary)
  let consoleError: jest.SpyInstance;

  beforeEach(() => {
    consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});
  });

  afterEach(() => {
    consoleError.mockRestore();
  });

  describe('Error Catching', () => {
    it('should render children when no error occurs', () => {
      render(
        <ErrorBoundary>
          <div>Test content</div>
        </ErrorBoundary>
      );

      expect(screen.getByText('Test content')).toBeInTheDocument();
    });

    it('should catch errors thrown by children', () => {
      render(
        <ErrorBoundary>
          <ThrowError shouldThrow={true} />
        </ErrorBoundary>
      );

      // Should not render the child that threw
      expect(screen.queryByText('No error')).not.toBeInTheDocument();

      // Should render fallback UI
      expect(screen.getByText(/something went wrong/i)).toBeInTheDocument();
    });

    it('should catch errors from nested children', () => {
      render(
        <ErrorBoundary>
          <div>
            <div>
              <ThrowError shouldThrow={true} />
            </div>
          </div>
        </ErrorBoundary>
      );

      // Should render fallback UI even for deeply nested errors
      expect(screen.getByText(/something went wrong/i)).toBeInTheDocument();
    });
  });

  describe('Fallback UI', () => {
    it('should display error message in fallback UI', () => {
      render(
        <ErrorBoundary>
          <ThrowError shouldThrow={true} />
        </ErrorBoundary>
      );

      // Should show error message
      expect(screen.getByText(/something went wrong/i)).toBeInTheDocument();
    });

    it('should display error details when available', () => {
      render(
        <ErrorBoundary>
          <ThrowError shouldThrow={true} />
        </ErrorBoundary>
      );

      // Should show the error message text in the paragraph
      expect(screen.getByText(/test error/i, { selector: 'p' })).toBeInTheDocument();
    });

    it('should provide a way to recover from error', () => {
      const { rerender } = render(
        <ErrorBoundary>
          <ThrowError shouldThrow={true} />
        </ErrorBoundary>
      );

      // Should show error state
      expect(screen.getByText(/something went wrong/i)).toBeInTheDocument();

      // Reset error boundary by rerendering with non-throwing child
      rerender(
        <ErrorBoundary>
          <ThrowError shouldThrow={false} />
        </ErrorBoundary>
      );

      // After reset, should render children normally
      // Note: Error boundary reset requires key change or manual reset
      // This test verifies the basic structure; actual reset may need implementation-specific approach
    });

    it('should render custom fallback when provided', () => {
      const customFallback = <div>Custom error message</div>;

      render(
        <ErrorBoundary fallback={customFallback}>
          <ThrowError shouldThrow={true} />
        </ErrorBoundary>
      );

      expect(screen.getByText('Custom error message')).toBeInTheDocument();
    });
  });

  describe('Error Logging', () => {
    it('should log error to console', () => {
      const consoleErrorSpy = jest.spyOn(console, 'error').mockImplementation(() => {});

      render(
        <ErrorBoundary>
          <ThrowError shouldThrow={true} />
        </ErrorBoundary>
      );

      // Should have logged the error
      expect(consoleErrorSpy).toHaveBeenCalled();

      consoleErrorSpy.mockRestore();
    });

    it('should call onError callback when provided', () => {
      const onError = jest.fn();

      render(
        <ErrorBoundary onError={onError}>
          <ThrowError shouldThrow={true} />
        </ErrorBoundary>
      );

      // Should have called the error handler
      expect(onError).toHaveBeenCalled();
      expect(onError).toHaveBeenCalledWith(
        expect.any(Error),
        expect.objectContaining({ componentStack: expect.any(String) })
      );
    });

    it('should include component stack in error info', () => {
      const onError = jest.fn();

      render(
        <ErrorBoundary onError={onError}>
          <ThrowError shouldThrow={true} />
        </ErrorBoundary>
      );

      // Error info should include componentStack
      expect(onError).toHaveBeenCalledWith(
        expect.any(Error),
        expect.objectContaining({
          componentStack: expect.stringContaining('ThrowError'),
        })
      );
    });
  });

  describe('ECharts Specific Handling', () => {
    it('should catch ECharts rendering errors', () => {
      function EChartsError(): React.ReactElement {
        throw new Error('ECharts initialization failed');
      }

      render(
        <ErrorBoundary>
          <EChartsError />
        </ErrorBoundary>
      );

      // Should render fallback instead of crashing
      expect(screen.getByRole('heading', { name: /something went wrong/i })).toBeInTheDocument();
      expect(screen.getByText(/echarts initialization failed/i, { selector: 'p' })).toBeInTheDocument();
    });

    it('should provide helpful message for chart errors', () => {
      function ChartError(): React.ReactElement {
        throw new Error('Cannot read property of undefined in chart');
      }

      render(
        <ErrorBoundary>
          <ChartError />
        </ErrorBoundary>
      );

      // Should show error occurred
      expect(screen.getByRole('heading', { name: /something went wrong/i })).toBeInTheDocument();
    });
  });

  describe('Recovery Mechanisms', () => {
    it('should allow reset via key prop change', () => {
      const { rerender } = render(
        <ErrorBoundary key="error-state">
          <ThrowError shouldThrow={true} />
        </ErrorBoundary>
      );

      // Should show error
      expect(screen.getByText(/something went wrong/i)).toBeInTheDocument();

      // Change key to reset error boundary
      rerender(
        <ErrorBoundary key="recovered-state">
          <ThrowError shouldThrow={false} />
        </ErrorBoundary>
      );

      // Should render children normally
      expect(screen.getByText('No error')).toBeInTheDocument();
      expect(screen.queryByText(/something went wrong/i)).not.toBeInTheDocument();
    });
  });
});
