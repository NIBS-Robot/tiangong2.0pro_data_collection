'use client';

import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { useAuth } from '@/contexts/AuthContext';
import { useReviewMode } from '@/contexts/ReviewModeContext';
import UserMenu from '@/components/auth/UserMenu';
import {
  ArrowLeftIcon,
  EyeIcon,
  EyeSlashIcon,
  ClockIcon,
  FolderIcon,
  BeakerIcon
} from '@heroicons/react/24/outline';
import DatasetIcon from '@/components/icons/DatasetIcon';

interface DatasetHeaderProps {
  datasetPath: string;
  modifiedCount?: number;
  onReviewChanges?: () => void;
  onShowOverview?: () => void;
  onShowHistory?: () => void;
  onShowInspection?: () => void;
  /**
   * Optional sidebar integration
   */
  sidebar?: {
    isOpen: boolean;
    onToggle: () => void;
  };
}

export default function DatasetHeader({ datasetPath, modifiedCount = 0, onReviewChanges, onShowOverview, onShowHistory, onShowInspection, sidebar }: DatasetHeaderProps) {
  const { isAuthenticated, loading } = useAuth();
  const { isReviewMode, toggleReviewMode } = useReviewMode();
  const router = useRouter();

  const handleToggleReviewMode = () => {
    // If exiting review mode with pending changes, show warning
    if (isReviewMode && modifiedCount > 0) {
      const confirmExit = window.confirm(
        `You have ${modifiedCount} unsaved ${modifiedCount === 1 ? 'change' : 'changes'}. Do you want to review them before exiting?\n\nClick "OK" to review changes, or "Cancel" to exit without saving.`
      );
      if (confirmExit && onReviewChanges) {
        onReviewChanges();
        return;
      }
    }
    toggleReviewMode();
  };

  const goBack = () => {
    router.back();
  };

  const datasetName = datasetPath.split('/').pop();

  return (
    <header className="bg-white border-b border-gray-200 fixed top-0 left-0 right-0 z-50">
      <div className="max-w-full mx-auto px-4 py-3">
        {/* Single row with all elements */}
        <div className="flex items-center relative">
          {/* Left side controls */}
          <div className="flex items-center gap-2">
            {/* Sidebar toggle button (integrated into header) */}
            {sidebar && (
              <button
                onClick={sidebar.onToggle}
                className="p-2 rounded-md hover:bg-gray-100 transition-colors"
                aria-label="Toggle sidebar"
                aria-expanded={sidebar.isOpen}
              >
                <svg
                  className="w-5 h-5 text-gray-600"
                  fill="none"
                  stroke="currentColor"
                  viewBox="0 0 24 24"
                >
                  {!sidebar.isOpen ? (
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M4 6h16M4 12h16M4 18h16"
                    />
                  ) : (
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M6 18L18 6M6 6l12 12"
                    />
                  )}
                </svg>
              </button>
            )}

            {/* Dataset navigation */}
            <button
              onClick={goBack}
              className="flex items-center gap-1 text-gray-600 hover:text-gray-900"
            >
              <ArrowLeftIcon className="w-4 h-4" />
              Back
            </button>

            <div className="flex items-center gap-2">
              <DatasetIcon size={20} />
              <h1 className="text-lg font-bold text-gray-900">
                {datasetName}
              </h1>
            </div>
          </div>

          {/* Centered app branding */}
          <div className="absolute left-1/2 transform -translate-x-1/2">
            <Link href="/" className="text-xl font-bold text-gray-900">
              DatasetHub
            </Link>
          </div>

          {/* Right side controls */}
          <div className="flex items-center gap-4 ml-auto">
            {/* Compact data exploration buttons */}
            <div className="flex items-center gap-1">
              {/* Raw Files Button */}
              <Link
                href={`/dataset/raw/${datasetPath}`}
                className="p-2 text-gray-600 hover:text-gray-900 hover:bg-gray-100 rounded-md transition-colors"
                title="View Raw Files"
              >
                <FolderIcon className="w-4 h-4" />
              </Link>
              {/* Overview Button */}
              <button
                onClick={onShowOverview}
                className="p-2 text-gray-600 hover:text-gray-900 hover:bg-gray-100 rounded-md transition-colors"
                title="Dataset Overview"
              >
                <DatasetIcon size={16} />
              </button>

              {/* Inspection Button */}
              <button
                onClick={onShowInspection}
                className="p-2 text-blue-600 hover:text-blue-900 hover:bg-blue-50 rounded-md transition-colors"
                title="Dataset Inspection"
              >
                <BeakerIcon className="w-4 h-4" />
              </button>

              {/* History Button */}
              <button
                onClick={onShowHistory}
                className="p-2 text-blue-600 hover:text-blue-900 hover:bg-blue-50 rounded-md transition-colors"
                title="Commit History"
              >
                <ClockIcon className="w-4 h-4" />
              </button>
            </div>

            {/* Divider */}
            <div className="h-6 w-px bg-gray-300" />

            {/* Review Changes Button - Only show when in review mode and there are changes */}
            {isReviewMode && modifiedCount > 0 && (
              <button
                onClick={onReviewChanges}
                className="flex items-center gap-2 px-3 py-2 text-sm rounded-md border transition-colors bg-amber-100 border-amber-300 text-amber-800 hover:bg-amber-200 relative"
                title="Review pending changes"
              >
                <span className="font-medium">Review Changes</span>
                <span className="bg-amber-600 text-white text-xs rounded-full px-1.5 py-0.5 min-w-[20px] text-center">
                  {modifiedCount}
                </span>
              </button>
            )}

            {/* Review Mode Toggle */}
            <button
              onClick={handleToggleReviewMode}
              className={`flex items-center gap-2 px-3 py-2 text-sm rounded-md border transition-colors ${
                isReviewMode
                  ? 'bg-orange-100 border-orange-300 text-orange-800 hover:bg-orange-200'
                  : 'bg-gray-100 border-gray-300 text-gray-700 hover:bg-gray-200'
              }`}
              title={isReviewMode ? 'Exit Review Mode' : 'Enter Review Mode'}
            >
              {isReviewMode ? (
                <EyeSlashIcon className="w-4 h-4" />
              ) : (
                <EyeIcon className="w-4 h-4" />
              )}
              <span className="font-medium">
                {isReviewMode ? 'Review On' : 'Review Off'}
              </span>
            </button>

            {!loading && (
              <>
                {isAuthenticated ? (
                  <UserMenu />
                ) : (
                  <Link
                    href="/auth"
                    className="bg-blue-500 hover:bg-blue-700 text-white font-bold py-2 px-4 rounded"
                  >
                    Sign In
                  </Link>
                )}
              </>
            )}
          </div>
        </div>

        {/* Dataset path on separate line but smaller */}
        <div className="mt-1 text-xs text-gray-500 ml-0">
          {datasetPath}
        </div>
      </div>
    </header>
  );
}
