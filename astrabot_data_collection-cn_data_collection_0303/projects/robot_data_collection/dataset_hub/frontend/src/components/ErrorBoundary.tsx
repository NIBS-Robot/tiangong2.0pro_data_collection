/**
 * Error Boundary component for catching and handling React errors
 * Feature: 001-responsive-dataset-view
 * Implements: T008 - ErrorBoundary for ECharts rendering failures
 */

'use client';

import React, { Component, ReactNode, ErrorInfo } from 'react';

interface ErrorBoundaryProps {
  /**
   * Child components to render
   */
  children: ReactNode;

  /**
   * Optional custom fallback UI
   */
  fallback?: ReactNode;

  /**
   * Optional callback when error occurs
   */
  onError?: (error: Error, errorInfo: ErrorInfo) => void;
}

interface ErrorBoundaryState {
  /**
   * Whether an error has been caught
   */
  hasError: boolean;

  /**
   * The caught error (if any)
   */
  error: Error | null;

  /**
   * Error information including component stack
   */
  errorInfo: ErrorInfo | null;
}

/**
 * Error Boundary component to catch rendering errors
 *
 * Catches errors in:
 * - ECharts initialization and rendering
 * - Data transformation errors
 * - Component rendering errors
 *
 * Features:
 * - Displays user-friendly error message
 * - Logs errors to console
 * - Provides optional error callback
 * - Supports custom fallback UI
 * - Can be reset by changing key prop
 *
 * @example
 * ```tsx
 * <ErrorBoundary
 *   onError={(error, errorInfo) => {
 *     // Log to error tracking service
 *     logErrorToService(error, errorInfo);
 *   }}
 * >
 *   <TimeSeriesPlot data={chartData} />
 * </ErrorBoundary>
 * ```
 */
class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = {
      hasError: false,
      error: null,
      errorInfo: null,
    };
  }

  /**
   * Static method called when an error is thrown
   */
  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    // Update state so next render shows fallback UI
    return {
      hasError: true,
      error,
      errorInfo: null,
    };
  }

  /**
   * Called after error is caught
   * Used for logging and side effects
   */
  componentDidCatch(error: Error, errorInfo: ErrorInfo): void {
    // Log error to console
    console.error('ErrorBoundary caught an error:', error, errorInfo);

    // Update state with error info
    this.setState({
      errorInfo,
    });

    // Call optional error handler
    if (this.props.onError) {
      this.props.onError(error, errorInfo);
    }
  }

  /**
   * Render fallback UI or children
   */
  render(): ReactNode {
    if (this.state.hasError) {
      // If custom fallback provided, use it
      if (this.props.fallback) {
        return this.props.fallback;
      }

      // Default fallback UI
      return (
        <div
          style={{
            padding: '20px',
            margin: '20px 0',
            backgroundColor: '#fee',
            border: '1px solid #fcc',
            borderRadius: '4px',
            color: '#c33',
          }}
        >
          <h2 style={{ margin: '0 0 10px 0', fontSize: '18px', fontWeight: 'bold' }}>
            Something went wrong
          </h2>
          <p style={{ margin: '0 0 10px 0' }}>
            {this.state.error?.message || 'An unexpected error occurred'}
          </p>
          <details style={{ cursor: 'pointer' }}>
            <summary>Error details</summary>
            <pre
              style={{
                marginTop: '10px',
                padding: '10px',
                backgroundColor: '#fff',
                border: '1px solid #fcc',
                borderRadius: '4px',
                fontSize: '12px',
                overflow: 'auto',
                maxHeight: '200px',
              }}
            >
              {this.state.error?.stack}
              {this.state.errorInfo?.componentStack}
            </pre>
          </details>
          <p style={{ marginTop: '10px', fontSize: '14px', color: '#666' }}>
            Try refreshing the page or contact support if the problem persists.
          </p>
        </div>
      );
    }

    // No error, render children normally
    return this.props.children;
  }
}

export default ErrorBoundary;
