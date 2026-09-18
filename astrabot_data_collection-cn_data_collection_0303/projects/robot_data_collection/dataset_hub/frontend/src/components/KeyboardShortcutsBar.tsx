'use client';

import { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { QuestionMarkCircleIcon, XMarkIcon } from '@heroicons/react/24/outline';

interface KeyboardShortcut {
  key: string;
  description: string;
  group?: string;
}

interface KeyboardShortcutsBarProps {
  shortcuts?: KeyboardShortcut[];
  isReviewMode?: boolean;
  className?: string;
}

const DEFAULT_SHORTCUTS: KeyboardShortcut[] = [
  { key: '←/→', description: 'Seek Timeline', group: 'video' },
  { key: '1-5', description: 'Set Quality', group: 'quality' },
  { key: 'Space', description: 'Play/Pause', group: 'video' },
  { key: 'R', description: 'Toggle Review Mode', group: 'action' },
  { key: 'F', description: 'Open Filter', group: 'action' },
  { key: '?', description: 'Help', group: 'help' }
];

export default function KeyboardShortcutsBar({
  shortcuts = DEFAULT_SHORTCUTS,
  isReviewMode = false,
  className = ''
}: KeyboardShortcutsBarProps) {
  const [isVisible, setIsVisible] = useState(true);
  const [showFullHelp, setShowFullHelp] = useState(false);

  // Auto-hide after user becomes familiar (can be stored in localStorage)
  useEffect(() => {
    const hideCount = localStorage.getItem('keyboard-shortcuts-hide-count');
    if (hideCount && parseInt(hideCount) > 5) {
      setIsVisible(false);
    }
  }, []);

  const toggleVisibility = () => {
    setIsVisible(!isVisible);
    const count = parseInt(localStorage.getItem('keyboard-shortcuts-hide-count') || '0');
    localStorage.setItem('keyboard-shortcuts-hide-count', (count + 1).toString());
  };

  const allShortcuts: KeyboardShortcut[] = [
    { key: '1', description: 'Mark as Smooth', group: 'Quality' },
    { key: '2', description: 'Mark as Corrected', group: 'Quality' },
    { key: '3', description: 'Mark as Failed', group: 'Quality' },
    { key: '4', description: 'Mark as Aborted', group: 'Quality' },
    { key: '5', description: 'Mark as Unlabelled', group: 'Quality' },
    { key: 'Space', description: 'Play/Pause video', group: 'Video' },
    { key: '←/→', description: 'Seek backward/forward (1 second)', group: 'Video' },
    { key: 'M', description: 'Mute/Unmute', group: 'Video' },
    { key: 'Shift + <', description: 'Decrease speed', group: 'Video' },
    { key: 'Shift + >', description: 'Increase speed', group: 'Video' },
    { key: 'R', description: 'Toggle review mode', group: 'Actions' },
    { key: 'F', description: 'Open filter panel', group: 'Actions' },
    { key: '?', description: 'Show this help', group: 'Help' }
  ];

  const groupedShortcuts = allShortcuts.reduce((acc, shortcut) => {
    const group = shortcut.group || 'Other';
    if (!acc[group]) acc[group] = [];
    acc[group].push(shortcut);
    return acc;
  }, {} as Record<string, KeyboardShortcut[]>);

  return (
    <>
      {/* Shortcuts Hint Bar */}
      <AnimatePresence>
        {isVisible && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 20 }}
            transition={{ duration: 0.2 }}
            className={`fixed bottom-4 left-1/2 transform -translate-x-1/2 z-40 ${className}`}
          >
            <div className={`flex items-center gap-3 px-4 py-2 rounded-lg shadow-lg backdrop-blur-sm ${
              isReviewMode ? 'bg-orange-50/95 border border-orange-200' : 'bg-white/95 border border-gray-200'
            }`}>
              {shortcuts.slice(0, 6).map((shortcut, index) => (
                <div key={index} className="flex items-center gap-1.5">
                  <kbd className={`px-2 py-1 text-xs font-medium rounded ${
                    isReviewMode ? 'bg-orange-100 text-orange-700' : 'bg-gray-100 text-gray-700'
                  }`}>
                    {shortcut.key}
                  </kbd>
                  <span className="text-xs text-gray-600">{shortcut.description}</span>
                  {index < shortcuts.length - 1 && (
                    <span className="ml-2 text-gray-300">|</span>
                  )}
                </div>
              ))}

              <button
                onClick={() => setShowFullHelp(true)}
                className="ml-2 p-1 hover:bg-gray-100 rounded transition-colors"
                title="Show all shortcuts"
              >
                <QuestionMarkCircleIcon className="w-4 h-4 text-gray-500" />
              </button>

              <button
                onClick={toggleVisibility}
                className="p-1 hover:bg-gray-100 rounded transition-colors"
                title="Hide shortcuts bar"
              >
                <XMarkIcon className="w-4 h-4 text-gray-400" />
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Floating Toggle Button (when hidden) */}
      <AnimatePresence>
        {!isVisible && (
          <motion.button
            initial={{ opacity: 0, scale: 0.8 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.8 }}
            onClick={toggleVisibility}
            className="fixed bottom-4 right-4 p-2 bg-white border border-gray-200 rounded-lg shadow-md hover:shadow-lg transition-shadow z-40"
            title="Show keyboard shortcuts"
          >
            <QuestionMarkCircleIcon className="w-5 h-5 text-gray-600" />
          </motion.button>
        )}
      </AnimatePresence>

      {/* Full Help Dialog */}
      <AnimatePresence>
        {showFullHelp && (
          <>
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 0.5 }}
              exit={{ opacity: 0 }}
              className="fixed inset-0 bg-black z-50"
              onClick={() => setShowFullHelp(false)}
            />
            <motion.div
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.95 }}
              className="fixed top-1/2 left-1/2 transform -translate-x-1/2 -translate-y-1/2 w-[600px] max-h-[80vh] overflow-auto bg-white rounded-xl shadow-2xl z-50"
            >
              <div className="sticky top-0 bg-white border-b px-6 py-4 flex items-center justify-between">
                <h2 className="text-lg font-semibold text-gray-900">Keyboard Shortcuts</h2>
                <button
                  onClick={() => setShowFullHelp(false)}
                  className="p-1 hover:bg-gray-100 rounded-lg transition-colors"
                >
                  <XMarkIcon className="w-5 h-5 text-gray-500" />
                </button>
              </div>

              <div className="p-6 space-y-6">
                {Object.entries(groupedShortcuts).map(([group, shortcuts]) => (
                  <div key={group}>
                    <h3 className="text-sm font-medium text-gray-900 mb-3">{group}</h3>
                    <div className="space-y-2">
                      {shortcuts.map((shortcut, index) => (
                        <div key={index} className="flex items-center justify-between py-1.5">
                          <span className="text-sm text-gray-600">{shortcut.description}</span>
                          <kbd className="px-2.5 py-1.5 text-xs font-medium bg-gray-100 text-gray-700 rounded border border-gray-200">
                            {shortcut.key}
                          </kbd>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>

              <div className="px-6 py-3 bg-gray-50 border-t text-center">
                <p className="text-xs text-gray-500">
                  Press <kbd className="px-1.5 py-0.5 text-xs bg-gray-200 rounded">Esc</kbd> to close
                </p>
              </div>
            </motion.div>
          </>
        )}
      </AnimatePresence>
    </>
  );
}
