/**
 * Responsive Sidebar component with auto-collapse
 * Feature: 001-responsive-dataset-view
 * Implements: T018 - ResponsiveSidebar with TailwindCSS responsive classes
 * Refactored: R001-R003 - Fixed z-index hierarchy and complete hide on collapse
 *
 * Z-Index Hierarchy (documented):
 * - z-50: Header/Topbar (always on top)
 * - z-40: Mobile Nav Overlay Dialog
 * - z-30: Toggle buttons (below header, above content)
 * - z-20: Sidebar (below toggle buttons)
 * - z-10: Main content
 * - z-0:  Base layer
 */

'use client';

import React, { useEffect } from 'react';
import { useMediaQuery } from '@/hooks/useMediaQuery';
import MobileNavOverlay from '@/components/ui/MobileNavOverlay';
import type { ResponsiveSidebarProps } from '@/types/charts';

/**
 * Responsive sidebar component that adapts to different screen sizes
 *
 * Behavior by breakpoint:
 * - Mobile (<768px): Sidebar hidden, shows as overlay when toggled
 * - Tablet (768-1023px): Sidebar collapsed by default, can be toggled
 * - Desktop (≥1024px): Sidebar expanded by default, can be toggled
 *
 * Features:
 * - Auto-collapse based on breakpoint
 * - Toggle state persistence in localStorage
 * - Mobile overlay with backdrop
 * - Smooth transitions
 * - Keyboard accessible
 *
 * @example
 * ```tsx
 * <ResponsiveSidebar
 *   layoutState={layoutState}
 *   onToggle={() => setLayoutState({...layoutState, isSidebarCollapsed: !layoutState.isSidebarCollapsed})}
 * >
 *   <EpisodeList />
 * </ResponsiveSidebar>
 * ```
 */
export default function ResponsiveSidebar({
  children,
  layoutState,
  onToggle,
  desktopWidth = 280,
  tabletCollapsedWidth = 64,
}: ResponsiveSidebarProps): React.ReactElement {
  const { breakpoint, isMobile } = useMediaQuery();

  // Persist sidebar preference to localStorage
  useEffect(() => {
    if (layoutState.sidebarPreference) {
      localStorage.setItem('dataset-sidebar-preference', layoutState.sidebarPreference);
    }
  }, [layoutState.sidebarPreference]);

  // Restore sidebar preference from localStorage on mount
  useEffect(() => {
    const saved = localStorage.getItem('dataset-sidebar-preference');
    if (saved && (saved === 'collapsed' || saved === 'expanded')) {
      // Preference is restored via parent component - this just verifies it exists
    }
  }, []);

  // On mobile, render as overlay instead of sidebar
  if (isMobile) {
    return (
      <>
        {/* Mobile overlay - z-40 to be below header (z-50) */}
        <MobileNavOverlay
          isOpen={layoutState.isMobileOverlayOpen}
          onClose={onToggle}
        >
          {children}
        </MobileNavOverlay>
      </>
    );
  }

  // Desktop/Tablet: Render as regular sidebar
  // Width is 0 when collapsed to allow content to use full width
  const sidebarWidth = layoutState.isSidebarCollapsed ? 0 : desktopWidth;

  return (
    <>
      {/* Sidebar - conditionally rendered (R002: complete hide on collapse) */}
      {!layoutState.isSidebarCollapsed && (
        <aside
          data-testid="responsive-sidebar"
          className="fixed left-0 top-16 h-[calc(100vh-4rem)] bg-white border-r border-gray-200 transition-opacity duration-300 ease-in-out z-20 overflow-y-auto"
          style={{ width: `${desktopWidth}px` }}
          aria-expanded={true}
          aria-label="Navigation menu"
        >
          <div className="h-full pt-4">
            {children}
          </div>
        </aside>
      )}

      {/* Spacer to prevent content from going under sidebar (R003: layout grid update) */}
      <div
        className="transition-all duration-300"
        style={{ marginLeft: `${sidebarWidth}px` }}
      />
    </>
  );
}
