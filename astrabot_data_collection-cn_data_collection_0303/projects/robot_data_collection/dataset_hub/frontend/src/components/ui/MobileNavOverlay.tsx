/**
 * Mobile Navigation Overlay component
 * Feature: 001-responsive-dataset-view
 * Implements: T019 - MobileNavOverlay with HeadlessUI Dialog
 * Refactored: R001 - Updated z-index to z-40 (below header z-50)
 */

'use client';

import React, { Fragment, useEffect, useRef } from 'react';
import { Dialog, Transition } from '@headlessui/react';

interface MobileNavOverlayProps {
  /**
   * Whether the overlay is open
   */
  isOpen: boolean;

  /**
   * Callback when overlay should close
   */
  onClose: () => void;

  /**
   * Content to display in the overlay
   */
  children: React.ReactNode;
}

/**
 * Mobile navigation overlay component
 *
 * Features:
 * - Blur backdrop
 * - ESC key to close
 * - Click outside to close
 * - Focus trap
 * - Slide-in animation from left
 * - Touch gesture support (swipe to close)
 * - Prevents body scroll when open
 * - Accessible with ARIA attributes
 *
 * @example
 * ```tsx
 * <MobileNavOverlay isOpen={isMenuOpen} onClose={() => setIsMenuOpen(false)}>
 *   <NavigationMenu />
 * </MobileNavOverlay>
 * ```
 */
export default function MobileNavOverlay({
  isOpen,
  onClose,
  children,
}: MobileNavOverlayProps): React.ReactElement {
  const panelRef = useRef<HTMLDivElement>(null);
  const touchStartX = useRef<number>(0);

  // Handle touch gestures for swipe-to-close
  useEffect(() => {
    if (!isOpen) return;

    const panel = panelRef.current;
    if (!panel) return;

    const handleTouchStart = (e: TouchEvent) => {
      touchStartX.current = e.touches[0].clientX;
    };

    const handleTouchMove = (e: TouchEvent) => {
      const touchEndX = e.touches[0].clientX;
      const deltaX = touchEndX - touchStartX.current;

      // If swiping left significantly, close overlay
      if (deltaX < -100) {
        onClose();
      }
    };

    panel.addEventListener('touchstart', handleTouchStart);
    panel.addEventListener('touchmove', handleTouchMove);

    return () => {
      panel.removeEventListener('touchstart', handleTouchStart);
      panel.removeEventListener('touchmove', handleTouchMove);
    };
  }, [isOpen, onClose]);

  // Prevent body scroll when overlay is open
  useEffect(() => {
    if (isOpen) {
      document.body.style.overflow = 'hidden';
    } else {
      document.body.style.overflow = '';
    }

    return () => {
      document.body.style.overflow = '';
    };
  }, [isOpen]);

  return (
    <Transition appear show={isOpen} as={Fragment}>
      <Dialog
        as="div"
        className="relative z-40"
        onClose={onClose}
        data-testid="mobile-nav-overlay"
      >
        {/* Backdrop */}
        <Transition.Child
          as={Fragment}
          enter="ease-out duration-300"
          enterFrom="opacity-0"
          enterTo="opacity-100"
          leave="ease-in duration-200"
          leaveFrom="opacity-100"
          leaveTo="opacity-0"
        >
          <div
            className="fixed inset-0 bg-black/30 backdrop-blur-sm"
            data-testid="overlay-backdrop"
            aria-hidden="true"
          />
        </Transition.Child>

        {/* Panel Container */}
        <div className="fixed inset-0 overflow-hidden">
          <div className="absolute inset-0 overflow-hidden">
            <div className="pointer-events-none fixed inset-y-0 left-0 flex max-w-full">
              <Transition.Child
                as={Fragment}
                enter="transform transition ease-in-out duration-300"
                enterFrom="-translate-x-full"
                enterTo="translate-x-0"
                leave="transform transition ease-in-out duration-300"
                leaveFrom="translate-x-0"
                leaveTo="-translate-x-full"
              >
                <Dialog.Panel
                  ref={panelRef}
                  className="pointer-events-auto w-screen max-w-sm mobile-overlay"
                  data-testid="overlay-panel"
                >
                  <div className="flex h-full flex-col bg-white shadow-xl">
                    {/* Header with close button */}
                    <div className="flex items-center justify-between px-4 py-4 border-b border-gray-200">
                      <Dialog.Title className="text-lg font-semibold text-gray-900">
                        Navigation
                      </Dialog.Title>
                      <button
                        type="button"
                        className="rounded-md p-2 text-gray-400 hover:text-gray-500 hover:bg-gray-100"
                        onClick={onClose}
                        aria-label="Close navigation"
                      >
                        <svg
                          className="h-6 w-6"
                          fill="none"
                          viewBox="0 0 24 24"
                          strokeWidth={2}
                          stroke="currentColor"
                        >
                          <path
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            d="M6 18L18 6M6 6l12 12"
                          />
                        </svg>
                      </button>
                    </div>

                    {/* Content */}
                    <div className="flex-1 overflow-y-auto px-4 py-4">
                      {children}
                    </div>
                  </div>
                </Dialog.Panel>
              </Transition.Child>
            </div>
          </div>
        </div>
      </Dialog>
    </Transition>
  );
}
