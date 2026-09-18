'use client';

import { useEffect } from 'react';
import { useAuth } from '@/contexts/AuthContext';
import { useRouter } from 'next/navigation';
import FileBrowser from '@/components/file-browser';
import Header from '@/components/layout/Header';

export default function Home() {
  const { isAuthenticated, loading } = useAuth();
  const router = useRouter();

  // Redirect to auth if not authenticated
  useEffect(() => {
    if (!isAuthenticated && !loading) {
      router.push('/auth');
    }
  }, [isAuthenticated, loading, router]);

  // Show loading state while checking authentication
  if (loading) {
    return (
      <div className="min-h-screen bg-gray-100">
        <Header />
        <div className="flex items-center justify-center h-64 pt-16">
          <div className="text-gray-600">Loading...</div>
        </div>
      </div>
    );
  }

  // Don't render anything if not authenticated (redirect is in progress)
  if (!isAuthenticated) {
    return null;
  }

  return (
    <div className="min-h-screen bg-gray-100">
      <Header />
      <div className="p-4 pt-20">
        <div className="max-w-7xl mx-auto">
          <main className="bg-white rounded-lg shadow-sm" style={{ height: 'calc(100vh - 250px)' }}>
            <FileBrowser />
          </main>
        </div>
      </div>
    </div>
  );
}
