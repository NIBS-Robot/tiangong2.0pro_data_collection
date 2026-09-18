/**
 * Responsive Layout Hook
 * Feature: 001-responsive-dataset-view
 * Implements: T012a - Layout state management with useMediaQuery integration
 */

'use client';

import { useState, useEffect, useCallback } from 'react';
import { useMediaQuery } from './useMediaQuery';
import type { ResponsiveLayoutState } from '@/types/charts';

export interface UseResponsiveLayoutReturn {
  layoutState: ResponsiveLayoutState;
  toggleSidebar: () => void;
  closeMobileOverlay: () => void;
}

/**
 * Custom hook for managing responsive layout state
 *
 * Features:
 * - Integrates with useMediaQuery for breakpoint detection
 * - Auto-collapses sidebar on mobile/tablet
 * - Manages mobile overlay state
 * - Persists sidebar preference to localStorage
 * - Handles sidebar toggle logic per breakpoint
 *
 * @returns Layout state and toggle handlers
 *
 * @example
 * ```tsx
 * const { layoutState, toggleSidebar, closeMobileOverlay } = useResponsiveLayout();
 *
 * return (
 *   <ResponsiveSidebar
 *     layoutState={layoutState}
 *     onToggle={toggleSidebar}
 *   >
 *     <EpisodeList />
 *   </ResponsiveSidebar>
 * );
 * ```
 */
export function useResponsiveLayout(): UseResponsiveLayoutReturn {
  const { breakpoint, isMobile, isTablet, isDesktop } = useMediaQuery();

  // Initialize sidebar preference from localStorage
  const [sidebarPreference, setSidebarPreference] = useState<'collapsed' | 'expanded' | null>(() => {
    if (typeof window === 'undefined') return null;
    const saved = localStorage.getItem('dataset-sidebar-preference');
    if (saved === 'collapsed' || saved === 'expanded') {
      return saved;
    }
    return null;
  });

  // Mobile overlay state (only used on mobile breakpoint)
  const [isMobileOverlayOpen, setIsMobileOverlayOpen] = useState(false);

  // Determine if sidebar should be collapsed based on breakpoint and preference
  const isSidebarCollapsed = (() => {
    // Mobile: always "collapsed" (sidebar hidden, overlay used instead)
    if (isMobile) return true;

    // Desktop/Tablet: use preference, default to expanded on desktop, collapsed on tablet
    if (sidebarPreference !== null) {
      return sidebarPreference === 'collapsed';
    }

    // Default behavior: desktop expanded, tablet collapsed
    return isTablet;
  })();

  // Auto-close mobile overlay when switching to desktop/tablet
  useEffect(() => {
    if (!isMobile && isMobileOverlayOpen) {
      setIsMobileOverlayOpen(false);
    }
  }, [isMobile, isMobileOverlayOpen]);

  // Persist sidebar preference when it changes
  useEffect(() => {
    if (sidebarPreference !== null && typeof window !== 'undefined') {
      localStorage.setItem('dataset-sidebar-preference', sidebarPreference);
    }
  }, [sidebarPreference]);

  // Toggle sidebar handler
  const toggleSidebar = useCallback(() => {
    if (isMobile) {
      // On mobile: toggle overlay
      setIsMobileOverlayOpen(prev => !prev);
    } else {
      // On desktop/tablet: toggle sidebar collapse state
      setSidebarPreference(prev => {
        const currentState = prev !== null ? prev : (isTablet ? 'collapsed' : 'expanded');
        return currentState === 'collapsed' ? 'expanded' : 'collapsed';
      });
    }
  }, [isMobile, isTablet]);

  // Close mobile overlay handler (called by overlay's onClose)
  const closeMobileOverlay = useCallback(() => {
    setIsMobileOverlayOpen(false);
  }, []);

  // Compose layout state
  const layoutState: ResponsiveLayoutState = {
    currentBreakpoint: breakpoint,
    isSidebarCollapsed,
    isMobileOverlayOpen,
    isFocusedMode: isMobile, // Focused mode = mobile view
    sidebarPreference,
  };

  return {
    layoutState,
    toggleSidebar,
    closeMobileOverlay,
  };
}
