'use client';

import { XMarkIcon, ClockIcon } from '@heroicons/react/24/outline';
import { motion, AnimatePresence } from 'framer-motion';
import CommitHistory from './CommitHistory';

interface HistoryModalProps {
  isOpen: boolean;
  onClose: () => void;
  datasetPath: string;
}

export default function HistoryModal({
  isOpen,
  onClose,
  datasetPath
}: HistoryModalProps) {
  // Branch is the second element in the dataset path
  const parts = datasetPath.split('/');
  const branchName = parts[1] || 'main';

  return (
    <AnimatePresence>
      {isOpen && (
        <>
          {/* Backdrop with blur effect */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="fixed inset-0 bg-black/30 backdrop-blur-sm z-50"
            onClick={onClose}
          />

          {/* Modal */}
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.95 }}
            transition={{ duration: 0.2 }}
            className="fixed inset-0 flex items-center justify-center z-50 pointer-events-none"
          >
            <div className="bg-white rounded-lg shadow-xl w-[80%] h-[85vh] m-4 flex flex-col pointer-events-auto">
              {/* Fixed Header */}
              <div className="flex items-center justify-between p-6 border-b border-gray-200 flex-shrink-0">
                <div className="flex items-center gap-3">
                  <ClockIcon className="w-6 h-6 text-blue-600" />
                  <div>
                    <h2 className="text-xl font-bold text-gray-900">Commit History</h2>
                    <p className="text-sm text-gray-500 mt-0.5">Branch: {branchName} • Dataset: {datasetPath}</p>
                  </div>
                </div>
                <button
                  onClick={onClose}
                  className="p-2 hover:bg-gray-100 rounded-lg transition-colors"
                >
                  <XMarkIcon className="w-5 h-5 text-gray-500" />
                </button>
              </div>

              {/* Content */}
              <div className="flex-1 overflow-hidden">
                <CommitHistory branchName={branchName} datasetPath={datasetPath} />
              </div>
            </div>
          </motion.div>
        </>
      )}
    </AnimatePresence>
  );
}
