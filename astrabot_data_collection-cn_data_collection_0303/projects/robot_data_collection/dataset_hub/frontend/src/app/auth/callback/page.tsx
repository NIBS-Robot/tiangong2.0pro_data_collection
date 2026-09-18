'use client';

import { useEffect, useState, Suspense } from 'react';
import { useRouter, useSearchParams } from 'next/navigation';
import { useAuth } from '@/contexts/AuthContext';

function CallbackContent() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const { setAuthFromSSO } = useAuth();
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [authProcessed, setAuthProcessed] = useState(false);

  useEffect(() => {
    // Prevent duplicate processing
    if (authProcessed) return;

    const handleCallback = async () => {
      // First check for error in query params (from backend error redirects)
      const errorParam = searchParams.get('error');
      if (errorParam) {
        setError(`Authentication failed: ${errorParam}`);
        setLoading(false);
        setAuthProcessed(true);
        return;
      }

      // Function to process auth data
      const processAuthData = () => {
        const hash = window.location.hash;

        if (hash && hash.startsWith('#auth=')) {
          try {
            // Extract the base64 encoded auth data
            const encodedData = hash.substring(6); // Remove '#auth='

            // Decode the base64 data
            // Add padding if necessary
            const padding = '='.repeat((4 - encodedData.length % 4) % 4);
            const paddedData = encodedData + padding;

            const decodedString = atob(paddedData.replace(/-/g, '+').replace(/_/g, '/'));
            const authData = JSON.parse(decodedString);

            // Store the user and token
            if (authData.user && authData.token) {
              setAuthFromSSO(authData.user, authData.token);
              setAuthProcessed(true);

              // Clear the hash from URL for security
              window.history.replaceState(null, '', window.location.pathname);

              // Small delay to ensure state is updated before redirect
              setTimeout(() => {
                router.push('/');
              }, 100);
              return true;
            } else {
              throw new Error('Invalid authentication data received');
            }
          } catch (err) {
            setError(err instanceof Error ? err.message : 'Failed to process authentication data');
            setLoading(false);
            setAuthProcessed(true);
            return false;
          }
        }
        return false;
      };

      // Try to process immediately
      if (processAuthData()) {
        return;
      }

      // If no hash yet, wait a bit and try again (handles race conditions)
      const checkInterval = setInterval(() => {
        if (processAuthData()) {
          clearInterval(checkInterval);
        }
      }, 50);

      // Timeout after 2 seconds
      setTimeout(() => {
        clearInterval(checkInterval);
        if (!authProcessed) {
          setError('No authentication data received. Please try logging in again.');
          setLoading(false);
          setAuthProcessed(true);
        }
      }, 2000);
    };

    handleCallback();
  }, [searchParams, router, setAuthFromSSO, authProcessed]);

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-gray-50">
        <div className="text-center">
          <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-500 mx-auto"></div>
          <p className="mt-4 text-gray-600">Completing sign in...</p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-gray-50">
        <div className="max-w-md w-full bg-white shadow-lg rounded-lg p-6">
          <div className="text-center">
            <div className="mx-auto flex items-center justify-center h-12 w-12 rounded-full bg-red-100">
              <svg className="h-6 w-6 text-red-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
              </svg>
            </div>
            <h2 className="mt-4 text-lg font-medium text-gray-900">Authentication Failed</h2>
            <p className="mt-2 text-sm text-gray-600">{error}</p>
            <button
              onClick={() => router.push('/auth')}
              className="mt-4 bg-blue-500 hover:bg-blue-700 text-white font-bold py-2 px-4 rounded"
            >
              Back to Login
            </button>
          </div>
        </div>
      </div>
    );
  }

  return null;
}

export default function CallbackPage() {
  return (
    <Suspense fallback={
      <div className="min-h-screen flex items-center justify-center bg-gray-50">
        <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-500"></div>
      </div>
    }>
      <CallbackContent />
    </Suspense>
  );
}
