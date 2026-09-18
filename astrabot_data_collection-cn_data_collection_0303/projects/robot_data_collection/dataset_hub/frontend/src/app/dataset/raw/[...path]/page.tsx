'use client';

import { useEffect } from 'react';
import { useParams, useRouter } from 'next/navigation';
import { useAuth } from '@/contexts/AuthContext';
import Header from '@/components/layout/Header';
import FileBrowser from '@/components/file-browser';

export default function DatasetRawViewPage() {
  const params = useParams();
  const router = useRouter();
  const { isAuthenticated, loading } = useAuth();

  const datasetPath = Array.isArray(params.path)
    ? params.path.join('/')
    : (params.path || '');

  useEffect(() => {
    if (!isAuthenticated && !loading) {
      router.push('/auth');
    }
  }, [isAuthenticated, loading, router]);

  if (loading) {
    return (
      <div className="min-h-screen bg-gray-100">
        <Header />
        <div className="flex items-center justify-center h-64">
          <div className="text-gray-600">Loading...</div>
        </div>
      </div>
    );
  }

  if (!isAuthenticated) {
    return null;
  }

  return (
    <div className="min-h-screen bg-gray-100">
      <Header />
      <div className="p-4">
        <div className="max-w-7xl mx-auto space-y-3">
          {/* Breadcrumb back to dataset */}
          <div className="text-sm">
            <button
              className="text-blue-600 hover:text-blue-800"
              onClick={() => router.push(`/dataset/${datasetPath}`)}
              title="Back to dataset overview"
            >
              ← Back to Dataset
            </button>
          </div>

          <h1 className="text-xl font-semibold text-gray-900">Raw Files</h1>

          <main className="bg-white rounded-lg shadow-sm" style={{ height: 'calc(100vh - 260px)' }}>
            <FileBrowser initialPath={datasetPath} basePath={datasetPath} />
          </main>
        </div>
      </div>
    </div>
  );
}
