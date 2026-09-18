/**
 * Custom hook for responsive breakpoint detection
 * Feature: 001-responsive-dataset-view
 * Implements: T007 - useMediaQuery hook
 */

'use client';

import { useState, useEffect } from 'react';
import type { Breakpoint, UseMediaQueryReturn } from '@/types/charts';
import { MEDIA_QUERIES } from '@/types/charts';

/**
 * Custom hook for detecting responsive breakpoints
 *
 * Handles:
 * - Breakpoint detection (mobile, tablet, desktop)
 * - Window resize listeners
 * - SSR compatibility (defaults to desktop to avoid hydration mismatch)
 * - Custom media query matching
 *
 * @returns Current breakpoint and helper functions
 *
 * @example
 * ```tsx
 * function MyComponent() {
 *   const { breakpoint, isMobile, isDesktop } = useMediaQuery();
 *
 *   return (
 *     <div>
 *       {isMobile && <MobileLayout />}
 *       {isDesktop && <DesktopLayout />}
 *     </div>
 *   );
 * }
 * ```
 */
export function useMediaQuery(): UseMediaQueryReturn {
  // Default to desktop for SSR to avoid hydration mismatch
  const [breakpoint, setBreakpoint] = useState<Breakpoint>('desktop');

  useEffect(() => {
    // Check if window and matchMedia are available (client-side only)
    if (typeof window === 'undefined' || !window.matchMedia) {
      return;
    }

    // Create media query lists for each breakpoint
    const mobileQuery = window.matchMedia(MEDIA_QUERIES.mobile);
    const tabletQuery = window.matchMedia(MEDIA_QUERIES.tablet);
    const desktopQuery = window.matchMedia(MEDIA_QUERIES.desktop);

    /**
     * Update breakpoint based on current media query matches
     */
    const updateBreakpoint = () => {
      if (mobileQuery.matches) {
        setBreakpoint('mobile');
      } else if (tabletQuery.matches) {
        setBreakpoint('tablet');
      } else if (desktopQuery.matches) {
        setBreakpoint('desktop');
      }
    };

    // Set initial breakpoint
    updateBreakpoint();

    // Create event listeners for media query changes
    const handleMobileChange = (e: MediaQueryListEvent) => {
      if (e.matches) {
        setBreakpoint('mobile');
      }
    };

    const handleTabletChange = (e: MediaQueryListEvent) => {
      if (e.matches) {
        setBreakpoint('tablet');
      }
    };

    const handleDesktopChange = (e: MediaQueryListEvent) => {
      if (e.matches) {
        setBreakpoint('desktop');
      }
    };

    // Add event listeners
    mobileQuery.addEventListener('change', handleMobileChange);
    tabletQuery.addEventListener('change', handleTabletChange);
    desktopQuery.addEventListener('change', handleDesktopChange);

    // Cleanup function
    return () => {
      mobileQuery.removeEventListener('change', handleMobileChange);
      tabletQuery.removeEventListener('change', handleTabletChange);
      desktopQuery.removeEventListener('change', handleDesktopChange);
    };
  }, []);

  // Convenience booleans for breakpoint checks
  const isMobile = breakpoint === 'mobile';
  const isTablet = breakpoint === 'tablet';
  const isDesktop = breakpoint === 'desktop';

  /**
   * Function to match custom media queries
   * @param query - Media query string (e.g., '(min-width: 1200px)')
   * @returns True if query matches, false otherwise
   */
  const matches = (query: string): boolean => {
    if (typeof window === 'undefined' || !window.matchMedia) {
      return false;
    }
    return window.matchMedia(query).matches;
  };

  return {
    breakpoint,
    isMobile,
    isTablet,
    isDesktop,
    matches,
  };
}
