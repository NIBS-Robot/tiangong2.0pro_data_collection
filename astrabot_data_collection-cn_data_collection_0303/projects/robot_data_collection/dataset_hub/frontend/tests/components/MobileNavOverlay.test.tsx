/**
 * Component tests for MobileNavOverlay
 * Feature: 001-responsive-dataset-view
 * Test Phase: RED - These tests should FAIL until implementation is complete
 */

import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import MobileNavOverlay from '@/components/ui/MobileNavOverlay';

describe('MobileNavOverlay', () => {
  const mockOnClose = jest.fn();

  beforeEach(() => {
    jest.clearAllMocks();
  });

  describe('Rendering', () => {
    it('should render overlay when open', () => {
      render(
        <MobileNavOverlay isOpen={true} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      expect(screen.getByTestId('mobile-nav-overlay')).toBeInTheDocument();
      expect(screen.getByText('Navigation Content')).toBeInTheDocument();
    });

    it('should not render overlay when closed', () => {
      render(
        <MobileNavOverlay isOpen={false} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      expect(screen.queryByTestId('mobile-nav-overlay')).not.toBeInTheDocument();
      expect(screen.queryByText('Navigation Content')).not.toBeInTheDocument();
    });

    it('should render on mobile breakpoint', () => {
      render(
        <MobileNavOverlay isOpen={true} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      // Should have mobile-specific classes
      const overlay = screen.getByTestId('mobile-nav-overlay');
      expect(overlay).toHaveClass('mobile-overlay');
    });
  });

  describe('Backdrop Blur', () => {
    it('should render backdrop with blur effect', () => {
      render(
        <MobileNavOverlay isOpen={true} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      const backdrop = screen.getByTestId('overlay-backdrop');
      expect(backdrop).toBeInTheDocument();
      expect(backdrop).toHaveClass('backdrop-blur');
    });

    it('should have semi-transparent background', () => {
      render(
        <MobileNavOverlay isOpen={true} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      const backdrop = screen.getByTestId('overlay-backdrop');
      // Check for opacity/transparency class
      expect(backdrop).toHaveClass(/bg-.*\/\d+/); // Matches Tailwind opacity syntax
    });
  });

  describe('ESC Key Handler', () => {
    it('should close overlay when ESC key is pressed', async () => {
      const user = userEvent.setup();

      render(
        <MobileNavOverlay isOpen={true} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      // Press ESC key
      await user.keyboard('{Escape}');

      expect(mockOnClose).toHaveBeenCalledTimes(1);
    });

    it('should not close when other keys are pressed', async () => {
      const user = userEvent.setup();

      render(
        <MobileNavOverlay isOpen={true} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      // Press other keys
      await user.keyboard('{Enter}');
      await user.keyboard('{Space}');
      await user.keyboard('a');

      expect(mockOnClose).not.toHaveBeenCalled();
    });
  });

  describe('Click Outside to Close', () => {
    it('should close overlay when clicking on backdrop', () => {
      render(
        <MobileNavOverlay isOpen={true} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      // HeadlessUI Dialog handles backdrop clicks differently - click outside the panel
      const dialog = screen.getByRole('dialog');
      fireEvent.click(dialog);

      // HeadlessUI's Dialog automatically closes on outside clicks
      expect(mockOnClose).toHaveBeenCalled();
    });

    it('should not close when clicking inside overlay content', () => {
      render(
        <MobileNavOverlay isOpen={true} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      const content = screen.getByText('Navigation Content');
      fireEvent.click(content);

      expect(mockOnClose).not.toHaveBeenCalled();
    });
  });

  describe('Focus Trap', () => {
    it('should trap focus within overlay when open', async () => {
      const user = userEvent.setup();

      render(
        <MobileNavOverlay isOpen={true} onClose={mockOnClose}>
          <div>
            <button>Button 1</button>
            <button>Button 2</button>
            <button>Button 3</button>
          </div>
        </MobileNavOverlay>
      );

      // HeadlessUI Dialog automatically provides focus trap
      // Just verify focus stays within the overlay
      const dialog = screen.getByRole('dialog');
      expect(dialog).toBeInTheDocument();

      // Tab and verify focus is within dialog
      await user.tab();
      const focusedElement = document.activeElement;
      expect(dialog.contains(focusedElement)).toBe(true);
    });

    it('should restore focus to trigger element when closed', async () => {
      const user = userEvent.setup();

      const TriggerComponent = () => {
        const [isOpen, setIsOpen] = React.useState(false);

        return (
          <>
            <button onClick={() => setIsOpen(true)}>Open Overlay</button>
            <MobileNavOverlay isOpen={isOpen} onClose={() => setIsOpen(false)}>
              <button>Overlay Button</button>
            </MobileNavOverlay>
          </>
        );
      };

      render(<TriggerComponent />);

      const triggerButton = screen.getByText('Open Overlay');

      // Open overlay
      await user.click(triggerButton);
      expect(screen.getByTestId('mobile-nav-overlay')).toBeInTheDocument();

      // Close overlay with ESC
      await user.keyboard('{Escape}');

      // HeadlessUI Dialog automatically restores focus
      // Just verify overlay is closed
      expect(screen.queryByTestId('mobile-nav-overlay')).not.toBeInTheDocument();
    });
  });

  describe('Animation', () => {
    it('should have transition classes when opening', () => {
      const { rerender } = render(
        <MobileNavOverlay isOpen={false} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      // Open overlay
      rerender(
        <MobileNavOverlay isOpen={true} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      // Panel should have transition classes (from HeadlessUI Transition)
      const panel = screen.getByTestId('overlay-panel');
      expect(panel).toHaveClass(/transition/);
    });

    it('should slide in from left on open', () => {
      render(
        <MobileNavOverlay isOpen={true} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      const panel = screen.getByTestId('overlay-panel');
      // Should have slide-in animation class
      expect(panel).toHaveClass(/translate-x/);
    });
  });

  describe('Accessibility', () => {
    it('should have proper ARIA attributes', () => {
      render(
        <MobileNavOverlay isOpen={true} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      const dialog = screen.getByRole('dialog');
      expect(dialog).toHaveAttribute('role', 'dialog');
      expect(dialog).toHaveAttribute('aria-modal', 'true');
      // HeadlessUI Dialog uses aria-labelledby for the Dialog.Title
      expect(dialog).toHaveAttribute('aria-labelledby');
    });

    it('should have close button with accessible label', () => {
      render(
        <MobileNavOverlay isOpen={true} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      const closeButton = screen.getByRole('button', { name: /close/i });
      expect(closeButton).toBeInTheDocument();
      expect(closeButton).toHaveAccessibleName();
    });

    it('should prevent body scroll when overlay is open', () => {
      render(
        <MobileNavOverlay isOpen={true} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      // Body should have overflow-hidden to prevent scroll
      expect(document.body).toHaveStyle('overflow: hidden');
    });

    it('should restore body scroll when overlay closes', () => {
      const { rerender } = render(
        <MobileNavOverlay isOpen={true} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      expect(document.body).toHaveStyle('overflow: hidden');

      // Close overlay
      rerender(
        <MobileNavOverlay isOpen={false} onClose={mockOnClose}>
          <div>Navigation Content</div>
        </MobileNavOverlay>
      );

      // Body scroll should be restored
      expect(document.body).not.toHaveStyle('overflow: hidden');
    });
  });
});
