/**
 * Unit tests for useMediaQuery hook
 * Feature: 001-responsive-dataset-view
 * Test Phase: RED - These tests should FAIL until implementation is complete
 */

import { renderHook, act } from '@testing-library/react';
import { useMediaQuery } from '@/hooks/useMediaQuery';

/**
 * Mock window.matchMedia for testing
 */
function createMatchMediaMock(matches: boolean) {
  return (query: string) => ({
    matches,
    media: query,
    onchange: null,
    addListener: jest.fn(), // Deprecated
    removeListener: jest.fn(), // Deprecated
    addEventListener: jest.fn(),
    removeEventListener: jest.fn(),
    dispatchEvent: jest.fn(),
  });
}

describe('useMediaQuery', () => {
  let originalMatchMedia: typeof window.matchMedia;

  beforeEach(() => {
    // Save original matchMedia
    originalMatchMedia = window.matchMedia;
  });

  afterEach(() => {
    // Restore original matchMedia
    window.matchMedia = originalMatchMedia;
  });

  describe('Breakpoint Detection', () => {
    it('should detect mobile breakpoint when width < 768px', () => {
      // Mock mobile viewport
      window.matchMedia = createMatchMediaMock(true) as any;

      const { result } = renderHook(() => useMediaQuery());

      expect(result.current.breakpoint).toBe('mobile');
      expect(result.current.isMobile).toBe(true);
      expect(result.current.isTablet).toBe(false);
      expect(result.current.isDesktop).toBe(false);
    });

    it('should detect tablet breakpoint when width is 768-1023px', () => {
      // Mock tablet viewport
      window.matchMedia = ((query: string) => ({
        matches: query.includes('min-width: 768px') && query.includes('max-width: 1023px'),
        media: query,
        onchange: null,
        addListener: jest.fn(),
        removeListener: jest.fn(),
        addEventListener: jest.fn(),
        removeEventListener: jest.fn(),
        dispatchEvent: jest.fn(),
      })) as any;

      const { result } = renderHook(() => useMediaQuery());

      expect(result.current.breakpoint).toBe('tablet');
      expect(result.current.isMobile).toBe(false);
      expect(result.current.isTablet).toBe(true);
      expect(result.current.isDesktop).toBe(false);
    });

    it('should detect desktop breakpoint when width >= 1024px', () => {
      // Mock desktop viewport
      window.matchMedia = ((query: string) => ({
        matches: query.includes('min-width: 1024px'),
        media: query,
        onchange: null,
        addListener: jest.fn(),
        removeListener: jest.fn(),
        addEventListener: jest.fn(),
        removeEventListener: jest.fn(),
        dispatchEvent: jest.fn(),
      })) as any;

      const { result } = renderHook(() => useMediaQuery());

      expect(result.current.breakpoint).toBe('desktop');
      expect(result.current.isMobile).toBe(false);
      expect(result.current.isTablet).toBe(false);
      expect(result.current.isDesktop).toBe(true);
    });
  });

  describe('Resize Listeners', () => {
    it('should update breakpoint when window is resized', () => {
      const mobileListeners: Array<(e: any) => void> = [];
      const desktopListeners: Array<(e: any) => void> = [];

      // Mock matchMedia that allows dynamic changes
      window.matchMedia = ((query: string) => {
        const listeners = query.includes('max-width: 767px') ? mobileListeners : desktopListeners;
        const mql = {
          matches: query.includes('max-width: 767px'), // Initially mobile
          media: query,
          onchange: null,
          addListener: jest.fn(),
          removeListener: jest.fn(),
          addEventListener: jest.fn((event: string, listener: any) => {
            if (event === 'change') {
              listeners.push(listener);
            }
          }),
          removeEventListener: jest.fn(),
          dispatchEvent: jest.fn(),
        };
        return mql;
      }) as any;

      const { result } = renderHook(() => useMediaQuery());

      // Initially mobile
      expect(result.current.breakpoint).toBe('mobile');

      // Simulate resize to desktop
      act(() => {
        // Fire desktop change event (matches = true)
        desktopListeners.forEach(listener => {
          listener({ matches: true });
        });
      });

      // Should update to desktop
      expect(result.current.breakpoint).toBe('desktop');
    });

    it('should cleanup event listeners on unmount', () => {
      const removeEventListener = jest.fn();

      window.matchMedia = ((query: string) => ({
        matches: true,
        media: query,
        onchange: null,
        addListener: jest.fn(),
        removeListener: jest.fn(),
        addEventListener: jest.fn(),
        removeEventListener,
        dispatchEvent: jest.fn(),
      })) as any;

      const { unmount } = renderHook(() => useMediaQuery());

      // Unmount should call removeEventListener
      unmount();

      expect(removeEventListener).toHaveBeenCalled();
    });
  });

  describe('SSR Handling', () => {
    it('should handle missing window.matchMedia gracefully', () => {
      // Simulate SSR environment (no matchMedia)
      const originalWindow = global.window;
      // @ts-ignore
      delete global.window;

      // Should not throw
      expect(() => {
        renderHook(() => useMediaQuery());
      }).not.toThrow();

      // Restore window
      global.window = originalWindow;
    });

    it('should default to desktop breakpoint in SSR', () => {
      // Mock SSR environment
      window.matchMedia = undefined as any;

      const { result } = renderHook(() => useMediaQuery());

      // Should default to desktop to avoid hydration mismatch
      expect(result.current.breakpoint).toBe('desktop');
    });
  });

  describe('Custom Query Matching', () => {
    it('should provide matches() function for custom queries', () => {
      window.matchMedia = createMatchMediaMock(true) as any;

      const { result } = renderHook(() => useMediaQuery());

      expect(result.current.matches).toBeDefined();
      expect(typeof result.current.matches).toBe('function');
    });

    it('should return correct match status for custom query', () => {
      window.matchMedia = ((query: string) => ({
        matches: query === '(min-width: 1200px)',
        media: query,
        onchange: null,
        addListener: jest.fn(),
        removeListener: jest.fn(),
        addEventListener: jest.fn(),
        removeEventListener: jest.fn(),
        dispatchEvent: jest.fn(),
      })) as any;

      const { result } = renderHook(() => useMediaQuery());

      expect(result.current.matches('(min-width: 1200px)')).toBe(true);
      expect(result.current.matches('(max-width: 600px)')).toBe(false);
    });
  });
});
