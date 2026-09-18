'use client';

import { useEffect, useRef } from 'react';
import { motion, AnimatePresence } from 'framer-motion';

interface PlaybackSpeedPopupProps {
  isOpen: boolean;
  onClose: () => void;
  anchorRef?: React.RefObject<HTMLElement | null>;
  playbackRate: number;
  onChange: (rate: number) => void;
  isReviewMode?: boolean;
}

const SPEED_OPTIONS: number[] = [0.5, 0.75, 1, 1.25, 1.5, 2, 3];

export default function PlaybackSpeedPopup({
  isOpen,
  onClose,
  anchorRef,
  playbackRate,
  onChange,
  isReviewMode = false
}: PlaybackSpeedPopupProps) {
  const popupRef = useRef<HTMLDivElement>(null);

  // Close on outside click
  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (isOpen &&
          popupRef.current &&
          !popupRef.current.contains(event.target as Node) &&
          anchorRef?.current &&
          !anchorRef.current.contains(event.target as Node)) {
        onClose();
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, [isOpen, onClose, anchorRef]);

  const getPopupStyle = () => {
    if (anchorRef?.current) {
      const rect = anchorRef.current.getBoundingClientRect();
      return {
        position: 'fixed' as const,
        // Always pop UP above the anchor using bottom positioning
        bottom: `${window.innerHeight - rect.top + 8}px`,
        left: `${Math.min(rect.left, window.innerWidth - 160)}px`,
        zIndex: 60 as const
      };
    }
    return {
      position: 'fixed' as const,
      top: '50%',
      left: '50%',
      transform: 'translate(-50%, -50%)',
      zIndex: 60
    };
  };

  return (
    <AnimatePresence>
      {isOpen && (
        <motion.div
          ref={popupRef}
          style={getPopupStyle()}
          initial={{ opacity: 0, scale: 0.95, y: -6 }}
          animate={{ opacity: 1, scale: 1, y: 0 }}
          exit={{ opacity: 0, scale: 0.95, y: -6 }}
          transition={{ duration: 0.15, ease: 'easeOut' }}
          className={`w-36 ${isReviewMode ? 'bg-orange-50 border-orange-200' : 'bg-white border-gray-200'} border rounded-md shadow-xl overflow-hidden`}
        >
          <div className="py-1">
            {SPEED_OPTIONS.map((rate) => (
              <button
                key={rate}
                onClick={() => { onChange(rate); onClose(); }}
                className={`w-full px-3 py-1.5 text-left text-sm hover:bg-gray-50 ${playbackRate === rate ? 'text-blue-700 font-medium' : 'text-gray-700'}`}
                title={`${rate}x`}
              >
                {rate}x
              </button>
            ))}
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
