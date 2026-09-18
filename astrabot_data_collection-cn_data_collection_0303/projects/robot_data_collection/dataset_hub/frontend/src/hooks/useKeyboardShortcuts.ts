'use client';

import { useEffect, useCallback } from 'react';
import { EpisodeQuality } from '@/types/api';

export interface KeyboardShortcutsConfig {
  // Quality Assignment
  onSetQuality?: (quality: EpisodeQuality) => void;

  // Video/Timeline Controls
  onPlayPause?: () => void;
  onSeekForward?: () => void;  // Seek forward in timeline
  onSeekBackward?: () => void; // Seek backward in timeline
  onVolumeUp?: () => void;
  onVolumeDown?: () => void;
  onMute?: () => void;
  onSpeedUp?: () => void;
  onSpeedDown?: () => void;

  // Actions
  onToggleReviewMode?: () => void;
  onOpenFilter?: () => void;
  onShowHelp?: () => void;

  // Control
  enabled?: boolean;
}

const QUALITY_MAP: Record<string, EpisodeQuality> = {
  '1': 'smooth',
  '2': 'corrected',
  '3': 'fail',
  '4': 'abort',
  '5': 'N/A'
};

export function useKeyboardShortcuts(config: KeyboardShortcutsConfig) {
  const {
    onSetQuality,
    onPlayPause,
    onSeekForward,
    onSeekBackward,
    onVolumeUp,
    onVolumeDown,
    onMute,
    onSpeedUp,
    onSpeedDown,
    onToggleReviewMode,
    onOpenFilter,
    onShowHelp,
    enabled = true
  } = config;

  const handleKeyDown = useCallback((event: KeyboardEvent) => {
    // Don't handle shortcuts if disabled
    if (!enabled) return;

    // Don't handle shortcuts when typing in input fields
    const target = event.target as HTMLElement;
    if (target.tagName === 'INPUT' ||
        target.tagName === 'TEXTAREA' ||
        target.isContentEditable) {
      return;
    }

    // Prevent default for handled keys
    let handled = true;

    // Check for modifier keys
    const ctrl = event.ctrlKey || event.metaKey;
    const shift = event.shiftKey;

    switch (event.key) {

      // Timeline Seek (Left/Right)
      case 'ArrowRight':
        if (onSeekForward) {
          onSeekForward();
        }
        break;

      case 'ArrowLeft':
        if (onSeekBackward) {
          onSeekBackward();
        }
        break;



      // Quality Assignment
      case '1':
      case '2':
      case '3':
      case '4':
      case '5':
        if (!ctrl && !shift && onSetQuality) {
          onSetQuality(QUALITY_MAP[event.key]);
        }
        break;

      // Video Controls
      case ' ':
        if (onPlayPause) {
          event.preventDefault(); // Prevent page scroll
          onPlayPause();
        }
        break;


      case 'm':
      case 'M':
        if (!ctrl && onMute) {
          onMute();
        }
        break;

      case ',':
      case '<':
        if (shift && onSpeedDown) {
          onSpeedDown();
        }
        break;

      case '.':
      case '>':
        if (shift && onSpeedUp) {
          onSpeedUp();
        }
        break;

      // Actions

      case 'r':
      case 'R':
        if (!ctrl && !shift && onToggleReviewMode) {
          onToggleReviewMode();
        }
        break;

      case 'f':
      case 'F':
        if (!ctrl && !shift && onOpenFilter) {
          onOpenFilter();
        }
        break;

      case '?':
      case '/':
        if (event.shiftKey && event.key === '?' && onShowHelp) {
          event.preventDefault();
          onShowHelp();
        }
        break;

      default:
        handled = false;
    }

    if (handled) {
      event.stopPropagation();
    }
  }, [
    enabled,
    onSetQuality,
    onPlayPause,
    onSeekForward,
    onSeekBackward,
    onVolumeUp,
    onVolumeDown,
    onMute,
    onSpeedUp,
    onSpeedDown,
    onToggleReviewMode,
    onOpenFilter,
    onShowHelp
  ]);

  useEffect(() => {
    if (enabled) {
      window.addEventListener('keydown', handleKeyDown);
      return () => {
        window.removeEventListener('keydown', handleKeyDown);
      };
    }
  }, [enabled, handleKeyDown]);

  // Return shortcuts list for display
  return {
    shortcuts: [
      { key: '←/→', description: 'Seek backward/forward' },
      { key: '1-5', description: 'Set quality' },
      { key: 'Space', description: 'Play/Pause' },
      { key: 'R', description: 'Toggle review mode' },
      { key: 'F', description: 'Open filter' },
      { key: '?', description: 'Show help' }
    ]
  };
}
