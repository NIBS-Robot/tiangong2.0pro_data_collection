'use client';

import { useState } from 'react';

export default function LoginForm() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleSSOLogin = async () => {
    setLoading(true);
    setError('');

    try {
      // Use relative URL - works with reverse proxy routing /api/* to backend
      const response = await fetch('/api/v1/auth/sso/login');
      const data = await response.json();

      if (data.auth_url) {
        // Redirect to Authentik login page
        window.location.href = data.auth_url;
      } else {
        throw new Error('Failed to get SSO login URL');
      }
    } catch (error) {
      setError(error instanceof Error ? error.message : 'SSO login failed');
      setLoading(false);
    }
  };

  return (
    <div className="w-full max-w-md">
      <div className="bg-white shadow-md rounded px-8 pt-6 pb-8 mb-4">
        <h2 className="text-2xl font-bold mb-6 text-center text-gray-800">
          Welcome to DatasetHub
        </h2>

        <p className="text-gray-600 text-center mb-8">
          Sign in with your organization account to continue
        </p>

        {error && (
          <div className="bg-red-100 border border-red-400 text-red-700 px-4 py-3 rounded mb-4">
            {error}
          </div>
        )}

        <button
          type="button"
          onClick={handleSSOLogin}
          disabled={loading}
          className="bg-blue-600 hover:bg-blue-700 disabled:bg-blue-400 text-white font-bold py-3 px-4 rounded focus:outline-none focus:shadow-outline w-full flex items-center justify-center gap-2"
        >
          <svg className="w-5 h-5" fill="currentColor" viewBox="0 0 20 20">
            <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-6-3a2 2 0 11-4 0 2 2 0 014 0zm-2 4a5 5 0 00-4.546 2.916A5.986 5.986 0 0010 16a5.986 5.986 0 004.546-2.084A5 5 0 0010 11z" clipRule="evenodd" />
          </svg>
          {loading ? 'Redirecting...' : 'Sign in with SSO'}
        </button>

        <div className="mt-6 text-center text-sm text-gray-500">
          <p>Secure authentication powered by Authentik</p>
        </div>
      </div>
    </div>
  );
}
