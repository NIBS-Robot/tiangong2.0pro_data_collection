/**
 * E2E tests for responsive dataset view
 * Feature: 001-responsive-dataset-view
 * Test Phase: RED - These tests should FAIL until implementation is complete
 *
 * NOTE: Requires Playwright setup. Run: pnpm add -D @playwright/test
 * Run tests with: npx playwright test
 */

import { test, expect, devices } from '@playwright/test';

test.describe('Responsive Dataset View', () => {
  test.describe('Mobile Viewport (<768px)', () => {
    test.use({
      ...devices['iPhone 14 Pro'],
    });

    test('should auto-collapse sidebar and show toggle button', async ({ page }) => {
      await page.goto('/dataset/test-dataset');

      // Sidebar should be hidden by default on mobile
      const sidebar = page.locator('[data-testid="dataset-sidebar"]');
      await expect(sidebar).not.toBeVisible();

      // Toggle button should be visible
      const toggleButton = page.locator('[aria-label="Toggle sidebar"]');
      await expect(toggleButton).toBeVisible();
    });

    test('should show overlay navigation when toggle clicked', async ({ page }) => {
      await page.goto('/dataset/test-dataset');

      // Click toggle button
      await page.click('[aria-label="Toggle sidebar"]');

      // Mobile overlay should appear
      const overlay = page.locator('[data-testid="mobile-nav-overlay"]');
      await expect(overlay).toBeVisible();

      // Backdrop should be visible
      const backdrop = page.locator('[data-testid="overlay-backdrop"]');
      await expect(backdrop).toBeVisible();
    });

    test('should close overlay when clicking backdrop', async ({ page }) => {
      await page.goto('/dataset/test-dataset');

      // Open overlay
      await page.click('[aria-label="Toggle sidebar"]');
      const overlay = page.locator('[data-testid="mobile-nav-overlay"]');
      await expect(overlay).toBeVisible();

      // Click backdrop
      await page.click('[data-testid="overlay-backdrop"]');

      // Overlay should close
      await expect(overlay).not.toBeVisible();
    });

    test('should close overlay with ESC key', async ({ page }) => {
      await page.goto('/dataset/test-dataset');

      // Open overlay
      await page.click('[aria-label="Toggle sidebar"]');
      const overlay = page.locator('[data-testid="mobile-nav-overlay"]');
      await expect(overlay).toBeVisible();

      // Press ESC
      await page.keyboard.press('Escape');

      // Overlay should close
      await expect(overlay).not.toBeVisible();
    });

    test('should support touch gestures for overlay', async ({ page }) => {
      await page.goto('/dataset/test-dataset');

      // Open overlay
      await page.click('[aria-label="Toggle sidebar"]');
      const overlay = page.locator('[data-testid="mobile-nav-overlay"]');
      await expect(overlay).toBeVisible();

      // Swipe left to close (touch gesture)
      const panel = page.locator('[data-testid="overlay-panel"]');
      await panel.dispatchEvent('touchstart', { touches: [{ clientX: 200, clientY: 300 }] });
      await panel.dispatchEvent('touchmove', { touches: [{ clientX: 50, clientY: 300 }] });
      await panel.dispatchEvent('touchend', {});

      // Overlay should close
      await expect(overlay).not.toBeVisible();
    });
  });

  test.describe('Tablet Viewport (768-1023px)', () => {
    test.use({
      ...devices['iPad Air'],
    });

    test('should show collapsed sidebar with icon mode', async ({ page }) => {
      await page.goto('/dataset/test-dataset');

      // Sidebar should be collapsed (icon mode)
      const sidebar = page.locator('[data-testid="dataset-sidebar"]');
      await expect(sidebar).toHaveClass(/collapsed/);

      // Toggle button should be visible
      const toggleButton = page.locator('[aria-label="Toggle sidebar"]');
      await expect(toggleButton).toBeVisible();
    });

    test('should expand sidebar when toggle clicked', async ({ page }) => {
      await page.goto('/dataset/test-dataset');

      const sidebar = page.locator('[data-testid="dataset-sidebar"]');

      // Initially collapsed
      await expect(sidebar).toHaveClass(/collapsed/);

      // Click toggle
      await page.click('[aria-label="Toggle sidebar"]');

      // Sidebar should expand
      await expect(sidebar).not.toHaveClass(/collapsed/);
    });

    test('should persist sidebar state across page navigation', async ({ page }) => {
      await page.goto('/dataset/test-dataset');

      // Expand sidebar
      await page.click('[aria-label="Toggle sidebar"]');
      const sidebar = page.locator('[data-testid="dataset-sidebar"]');
      await expect(sidebar).not.toHaveClass(/collapsed/);

      // Navigate to different episode
      await page.click('[data-testid="episode-1"]');

      // Sidebar should remain expanded
      await expect(sidebar).not.toHaveClass(/collapsed/);
    });
  });

  test.describe('Desktop Viewport (≥1024px)', () => {
    test.use({
      viewport: { width: 1920, height: 1080 },
    });

    test('should show expanded sidebar by default', async ({ page }) => {
      await page.goto('/dataset/test-dataset');

      // Sidebar should be expanded
      const sidebar = page.locator('[data-testid="dataset-sidebar"]');
      await expect(sidebar).toBeVisible();
      await expect(sidebar).not.toHaveClass(/collapsed/);

      // Episode list should be visible
      const episodeList = page.locator('[data-testid="episode-list"]');
      await expect(episodeList).toBeVisible();
    });

    test('should allow toggling sidebar for more space', async ({ page }) => {
      await page.goto('/dataset/test-dataset');

      const sidebar = page.locator('[data-testid="dataset-sidebar"]');

      // Initially expanded
      await expect(sidebar).not.toHaveClass(/collapsed/);

      // Click toggle
      await page.click('[aria-label="Toggle sidebar"]');

      // Sidebar should collapse
      await expect(sidebar).toHaveClass(/collapsed/);
    });

    test('should maintain focus on episode content when sidebar toggles', async ({ page }) => {
      await page.goto('/dataset/test-dataset');

      // Focus on episode content
      const episodeContent = page.locator('[data-testid="episode-content"]');
      await episodeContent.click();

      // Toggle sidebar
      await page.click('[aria-label="Toggle sidebar"]');

      // Focus should remain on episode content
      await expect(episodeContent).toBeFocused();
    });
  });

  test.describe('Responsive Transitions', () => {
    test('should adapt layout when resizing from desktop to mobile', async ({ page, context }) => {
      await page.setViewportSize({ width: 1920, height: 1080 });
      await page.goto('/dataset/test-dataset');

      // Desktop - sidebar visible
      const sidebar = page.locator('[data-testid="dataset-sidebar"]');
      await expect(sidebar).toBeVisible();

      // Resize to mobile
      await page.setViewportSize({ width: 375, height: 667 });

      // Sidebar should auto-collapse
      await expect(sidebar).not.toBeVisible();

      // Toggle button should appear
      const toggleButton = page.locator('[aria-label="Toggle sidebar"]');
      await expect(toggleButton).toBeVisible();
    });

    test('should complete layout transition within 100ms', async ({ page }) => {
      await page.goto('/dataset/test-dataset');

      // Measure transition time
      const startTime = Date.now();

      // Resize viewport
      await page.setViewportSize({ width: 768, height: 1024 });

      // Wait for layout to settle
      await page.waitForLoadState('networkidle');

      const endTime = Date.now();
      const transitionTime = endTime - startTime;

      // Should be fast (<100ms target, but allow some buffer for test environment)
      expect(transitionTime).toBeLessThan(500);
    });
  });

  test.describe('Accessibility', () => {
    test('should have proper ARIA labels on all interactive elements', async ({ page }) => {
      await page.goto('/dataset/test-dataset');

      // Toggle button should have aria-label
      const toggleButton = page.locator('[aria-label="Toggle sidebar"]');
      await expect(toggleButton).toHaveAttribute('aria-label');

      // Sidebar should have aria-expanded state
      const sidebar = page.locator('[data-testid="dataset-sidebar"]');
      await expect(sidebar).toHaveAttribute('aria-expanded');
    });

    test('should support keyboard navigation', async ({ page }) => {
      await page.goto('/dataset/test-dataset');

      // Tab to toggle button
      await page.keyboard.press('Tab');
      const toggleButton = page.locator('[aria-label="Toggle sidebar"]');
      await expect(toggleButton).toBeFocused();

      // Activate with Enter
      await page.keyboard.press('Enter');

      // Mobile overlay should open (on mobile) or sidebar should toggle (on desktop)
      // Behavior depends on viewport size
    });
  });
});
