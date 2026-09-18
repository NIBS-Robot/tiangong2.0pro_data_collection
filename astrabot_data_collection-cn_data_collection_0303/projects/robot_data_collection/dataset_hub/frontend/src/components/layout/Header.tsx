'use client';

import Link from 'next/link';
import { useAuth } from '@/contexts/AuthContext';
import UserMenu from '@/components/auth/UserMenu';

interface HeaderProps {
  /**
   * Optional sidebar integration for pages with sidebars
   */
  sidebar?: {
    isOpen: boolean;
    onToggle: () => void;
  };
}

export default function Header({ sidebar }: HeaderProps) {
  const { isAuthenticated, loading } = useAuth();

  return (
    <header className="bg-white border-b border-gray-200 fixed top-0 left-0 right-0 z-50">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex justify-between items-center h-16">
          <div className="flex items-center gap-3">
            {/* Sidebar toggle button integrated into header */}
            {sidebar && (
              <button
                onClick={sidebar.onToggle}
                className="p-2 rounded-md hover:bg-gray-100 transition-colors"
                aria-label="Toggle sidebar"
                aria-expanded={sidebar.isOpen}
              >
                <svg
                  className="w-6 h-6 text-gray-600"
                  fill="none"
                  stroke="currentColor"
                  viewBox="0 0 24 24"
                >
                  {!sidebar.isOpen ? (
                    // Menu icon (collapsed)
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M4 6h16M4 12h16M4 18h16"
                    />
                  ) : (
                    // X icon (expanded)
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

            <Link href="/" className="text-xl font-bold text-gray-900">
              DatasetHub
            </Link>
          </div>

          <div className="flex items-center space-x-4">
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
      </div>
    </header>
  );
}
