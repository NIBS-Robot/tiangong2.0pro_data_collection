'use client';

import { useState } from 'react';
import { XMarkIcon } from '@heroicons/react/24/outline';
import { apiClient } from '@/lib/api';
import { BranchInfo } from '@/types/api';
import { useToast } from '@/contexts/ToastContext';

interface BranchCreateDialogProps {
  isOpen: boolean;
  onClose: () => void;
  sourceBranch?: string;
  onBranchCreated?: (branch: BranchInfo) => void;
  repo: string;
}

export default function BranchCreateDialog({
  isOpen,
  onClose,
  sourceBranch = 'main',
  onBranchCreated,
  repo
}: BranchCreateDialogProps) {
  const { showToast } = useToast();
  const [branchName, setBranchName] = useState('');
  const [isCreating, setIsCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleCreate = async () => {
    if (!branchName.trim()) {
      setError('Branch name is required');
      return;
    }

    setIsCreating(true);
    setError(null);

    try {
      const response = await apiClient.createBranch(repo, {
        branch_name: branchName.trim(),
        source_branch: sourceBranch
      });

      if (response.success && response.branch) {
        onBranchCreated?.(response.branch);
        onClose();
        setBranchName('');
        setError(null);
      } else {
        const errorMsg = response.error || 'Failed to create branch';
        setError(errorMsg);
        showToast('error', 'Branch Creation Failed', errorMsg);
      }
    } catch (err) {
      const errorMsg = err instanceof Error ? err.message : 'Failed to create branch';
      setError(errorMsg);
      showToast('error', 'Branch Creation Failed', errorMsg);
    } finally {
      setIsCreating(false);
    }
  };

  const handleClose = () => {
    if (!isCreating) {
      onClose();
      setBranchName('');
      setError(null);
    }
  };

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 overflow-y-auto">
      <div className="flex min-h-full items-center justify-center p-4">
        {/* Backdrop */}
        <div
          className="fixed inset-0 bg-black bg-opacity-50 transition-opacity"
          onClick={handleClose}
        />

        {/* Dialog */}
        <div className="relative bg-white rounded-lg shadow-xl max-w-md w-full">
          {/* Header */}
          <div className="flex items-center justify-between p-4 border-b">
            <h3 className="text-lg font-semibold">Fork Branch</h3>
            <button
              onClick={handleClose}
              className="text-gray-400 hover:text-gray-600 transition-colors"
              disabled={isCreating}
            >
              <XMarkIcon className="w-5 h-5" />
            </button>
          </div>

          {/* Body */}
          <div className="p-4">
            <div className="mb-4">
              <label className="block text-sm font-medium text-gray-700 mb-1">
                Source Branch
              </label>
              <input
                type="text"
                value={sourceBranch}
                disabled
                className="w-full px-3 py-2 border border-gray-300 rounded-md bg-gray-50 text-gray-600"
              />
            </div>

            <div className="mb-4">
              <label className="block text-sm font-medium text-gray-700 mb-1">
                New Branch Name
              </label>
              <input
                type="text"
                value={branchName}
                onChange={(e) => setBranchName(e.target.value)}
                placeholder="Enter branch name"
                className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
                disabled={isCreating}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !isCreating) {
                    handleCreate();
                  }
                }}
                autoFocus
              />
              <p className="mt-1 text-xs text-gray-500">
                Choose a descriptive name for your new branch
              </p>
            </div>

            {error && (
              <div className="mb-4 p-3 bg-red-50 border border-red-200 rounded-md">
                <p className="text-sm text-red-600">{error}</p>
              </div>
            )}
          </div>

          {/* Footer */}
          <div className="flex justify-end gap-3 p-4 border-t">
            <button
              onClick={handleClose}
              className="px-4 py-2 text-sm font-medium text-gray-700 hover:text-gray-900 transition-colors"
              disabled={isCreating}
            >
              Cancel
            </button>
            <button
              onClick={handleCreate}
              disabled={isCreating || !branchName.trim()}
              className="px-4 py-2 text-sm font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:bg-gray-400 disabled:cursor-not-allowed transition-colors"
            >
              {isCreating ? 'Creating...' : 'Create Branch'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
