/**
 * Component tests for ResponsiveSidebar
 * Feature: 001-responsive-dataset-view
 * Test Phase: RED - These tests should FAIL until implementation is complete
 */

import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import ResponsiveSidebar from '@/components/layout/ResponsiveSidebar';
import type { ResponsiveLayoutState } from '@/types/charts';

// Mock useMediaQuery hook
jest.mock('@/hooks/useMediaQuery', () => ({
  useMediaQuery: jest.fn(),
}));

import { useMediaQuery } from '@/hooks/useMediaQuery';
const mockUseMediaQuery = useMediaQuery as jest.MockedFunction<typeof useMediaQuery>;

describe('ResponsiveSidebar', () => {
  const mockOnToggle = jest.fn();
  const defaultLayoutState: ResponsiveLayoutState = {
    currentBreakpoint: 'desktop',
    isSidebarCollapsed: false,
    isMobileOverlayOpen: false,
    isFocusedMode: false,
    sidebarPreference: null,
  };

  beforeEach(() => {
    jest.clearAllMocks();
    // Default mock - desktop breakpoint
    mockUseMediaQuery.mockReturnValue({
      breakpoint: 'desktop',
      isMobile: false,
      isTablet: false,
      isDesktop: true,
      matches: jest.fn(),
    });
  });

  describe('Desktop Behavior', () => {
    it('should show expanded sidebar on desktop by default', () => {
      render(
        <ResponsiveSidebar
          layoutState={defaultLayoutState}
          onToggle={mockOnToggle}
        >
          <div>Sidebar Content</div>
        </ResponsiveSidebar>
      );

      // Sidebar content should be visible
      expect(screen.getByText('Sidebar Content')).toBeVisible();

      // Should not be collapsed
      const sidebar = screen.getByTestId('responsive-sidebar');
      expect(sidebar).not.toHaveClass('collapsed');
    });

    it('should allow toggling sidebar on desktop', () => {
      const { rerender } = render(
        <ResponsiveSidebar
          layoutState={defaultLayoutState}
          onToggle={mockOnToggle}
        >
          <div>Sidebar Content</div>
        </ResponsiveSidebar>
      );

      // Find and click toggle button
      const toggleButton = screen.getByRole('button', { name: /toggle sidebar/i });
      fireEvent.click(toggleButton);

      expect(mockOnToggle).toHaveBeenCalledTimes(1);

      // Rerender with collapsed state
      rerender(
        <ResponsiveSidebar
          layoutState={{ ...defaultLayoutState, isSidebarCollapsed: true }}
          onToggle={mockOnToggle}
        >
          <div>Sidebar Content</div>
        </ResponsiveSidebar>
      );

      // Sidebar should be collapsed
      const sidebar = screen.getByTestId('responsive-sidebar');
      expect(sidebar).toHaveClass('collapsed');
    });
  });

  describe('Tablet Behavior', () => {
    beforeEach(() => {
      mockUseMediaQuery.mockReturnValue({
        breakpoint: 'tablet',
        isMobile: false,
        isTablet: true,
        isDesktop: false,
        matches: jest.fn(),
      });
    });

    it('should show collapsed sidebar with toggle on tablet', () => {
      const tabletState: ResponsiveLayoutState = {
        ...defaultLayoutState,
        currentBreakpoint: 'tablet',
        isSidebarCollapsed: true,
      };

      render(
        <ResponsiveSidebar
          layoutState={tabletState}
          onToggle={mockOnToggle}
        >
          <div>Sidebar Content</div>
        </ResponsiveSidebar>
      );

      // Sidebar should be collapsed by default on tablet
      const sidebar = screen.getByTestId('responsive-sidebar');
      expect(sidebar).toHaveClass('collapsed');

      // Toggle button should be visible
      expect(screen.getByRole('button', { name: /toggle sidebar/i })).toBeInTheDocument();
    });

    it('should expand sidebar when toggled on tablet', () => {
      const collapsedState: ResponsiveLayoutState = {
        ...defaultLayoutState,
        currentBreakpoint: 'tablet',
        isSidebarCollapsed: true,
      };

      const { rerender } = render(
        <ResponsiveSidebar
          layoutState={collapsedState}
          onToggle={mockOnToggle}
        >
          <div>Sidebar Content</div>
        </ResponsiveSidebar>
      );

      // Click toggle
      fireEvent.click(screen.getByRole('button', { name: /toggle sidebar/i }));
      expect(mockOnToggle).toHaveBeenCalled();

      // Rerender with expanded state
      rerender(
        <ResponsiveSidebar
          layoutState={{ ...collapsedState, isSidebarCollapsed: false }}
          onToggle={mockOnToggle}
        >
          <div>Sidebar Content</div>
        </ResponsiveSidebar>
      );

      const sidebar = screen.getByTestId('responsive-sidebar');
      expect(sidebar).not.toHaveClass('collapsed');
    });
  });

  describe('Mobile Behavior', () => {
    beforeEach(() => {
      mockUseMediaQuery.mockReturnValue({
        breakpoint: 'mobile',
        isMobile: true,
        isTablet: false,
        isDesktop: false,
        matches: jest.fn(),
      });
    });

    it('should show overlay on mobile when toggle is clicked', () => {
      const mobileState: ResponsiveLayoutState = {
        ...defaultLayoutState,
        currentBreakpoint: 'mobile',
        isSidebarCollapsed: true,
        isMobileOverlayOpen: false,
      };

      const { rerender } = render(
        <ResponsiveSidebar
          layoutState={mobileState}
          onToggle={mockOnToggle}
        >
          <div>Sidebar Content</div>
        </ResponsiveSidebar>
      );

      // Sidebar content should not be visible initially (overlay closed)
      expect(screen.queryByText('Sidebar Content')).not.toBeVisible();

      // Click toggle to open overlay
      fireEvent.click(screen.getByRole('button', { name: /toggle sidebar/i }));
      expect(mockOnToggle).toHaveBeenCalled();

      // Rerender with overlay open
      rerender(
        <ResponsiveSidebar
          layoutState={{ ...mobileState, isMobileOverlayOpen: true }}
          onToggle={mockOnToggle}
        >
          <div>Sidebar Content</div>
        </ResponsiveSidebar>
      );

      // Sidebar content should now be visible in overlay
      expect(screen.getByText('Sidebar Content')).toBeVisible();
    });

    it('should render mobile overlay instead of regular sidebar', () => {
      const mobileState: ResponsiveLayoutState = {
        ...defaultLayoutState,
        currentBreakpoint: 'mobile',
        isSidebarCollapsed: true,
        isMobileOverlayOpen: true,
      };

      render(
        <ResponsiveSidebar
          layoutState={mobileState}
          onToggle={mockOnToggle}
        >
          <div>Sidebar Content</div>
        </ResponsiveSidebar>
      );

      // Should render overlay component
      expect(screen.getByTestId('mobile-nav-overlay')).toBeInTheDocument();
    });
  });

  describe('Toggle State Persistence', () => {
    it('should persist toggle state to localStorage', () => {
      const setItemSpy = jest.spyOn(Storage.prototype, 'setItem');

      const { rerender } = render(
        <ResponsiveSidebar
          layoutState={defaultLayoutState}
          onToggle={mockOnToggle}
        >
          <div>Sidebar Content</div>
        </ResponsiveSidebar>
      );

      // Toggle sidebar
      fireEvent.click(screen.getByRole('button', { name: /toggle sidebar/i }));

      // Rerender with collapsed state
      rerender(
        <ResponsiveSidebar
          layoutState={{ ...defaultLayoutState, isSidebarCollapsed: true, sidebarPreference: 'collapsed' }}
          onToggle={mockOnToggle}
        >
          <div>Sidebar Content</div>
        </ResponsiveSidebar>
      );

      // Should have called localStorage.setItem
      expect(setItemSpy).toHaveBeenCalledWith(
        'dataset-sidebar-preference',
        expect.any(String)
      );

      setItemSpy.mockRestore();
    });

    it('should restore toggle state from localStorage on mount', () => {
      const getItemSpy = jest.spyOn(Storage.prototype, 'getItem');
      getItemSpy.mockReturnValue('collapsed');

      render(
        <ResponsiveSidebar
          layoutState={{ ...defaultLayoutState, sidebarPreference: 'collapsed' }}
          onToggle={mockOnToggle}
        >
          <div>Sidebar Content</div>
        </ResponsiveSidebar>
      );

      // Should have called localStorage.getItem
      expect(getItemSpy).toHaveBeenCalledWith('dataset-sidebar-preference');

      getItemSpy.mockRestore();
    });
  });

  describe('useMediaQuery Integration', () => {
    it('should update layout when breakpoint changes', () => {
      mockUseMediaQuery.mockReturnValue({
        breakpoint: 'desktop',
        isMobile: false,
        isTablet: false,
        isDesktop: true,
        matches: jest.fn(),
      });

      const { rerender } = render(
        <ResponsiveSidebar
          layoutState={defaultLayoutState}
          onToggle={mockOnToggle}
        >
          <div>Sidebar Content</div>
        </ResponsiveSidebar>
      );

      // Initially desktop
      expect(screen.getByTestId('responsive-sidebar')).not.toHaveClass('collapsed');

      // Change to mobile
      mockUseMediaQuery.mockReturnValue({
        breakpoint: 'mobile',
        isMobile: true,
        isTablet: false,
        isDesktop: false,
        matches: jest.fn(),
      });

      rerender(
        <ResponsiveSidebar
          layoutState={{
            ...defaultLayoutState,
            currentBreakpoint: 'mobile',
            isSidebarCollapsed: true,
          }}
          onToggle={mockOnToggle}
        >
          <div>Sidebar Content</div>
        </ResponsiveSidebar>
      );

      // Should now show mobile overlay behavior
      expect(screen.queryByTestId('mobile-nav-overlay')).toBeInTheDocument();
    });
  });
});
