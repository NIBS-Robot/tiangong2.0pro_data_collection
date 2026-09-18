'use client';

import React, { createContext, useContext, useEffect, useState } from 'react';
import { User } from '@/types/api';
import { apiClient } from '@/lib/api';

interface AuthContextType {
  user: User | null;
  loading: boolean;
  isAuthenticated: boolean;
  logout: () => void;
  setAuthFromSSO: (user: User, token: string) => void;
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    // Skip auth check if we're on the callback page (it will handle auth itself)
    if (typeof window !== 'undefined' && window.location.pathname === '/auth/callback') {
      setLoading(false);
      return;
    }

    // Ensure ApiClient has the latest token from localStorage
    const token = localStorage.getItem('auth_token');

    if (token) {
      apiClient.setToken(token);
      // Add a small delay to ensure token is set before verification
      setTimeout(() => {
        checkAuthStatus();
      }, 100);
    } else {
      checkAuthStatus();
    }
  }, []);

  const checkAuthStatus = async () => {
    try {
      const tokenValid = await apiClient.verifyToken();

      if (tokenValid.valid) {
        const profile = await apiClient.getProfile();
        setUser(profile);
      } else {
        setUser(null);
      }
    } catch (error) {
      console.error('Auth check failed:', error);
      setUser(null);
    } finally {
      setLoading(false);
    }
  };

  const logout = () => {
    apiClient.logout();
    setUser(null);
    // Redirect to login page
    window.location.href = '/auth';
  };

  const setAuthFromSSO = (user: User, token: string) => {
    // Set the token in localStorage with correct key for ApiClient
    localStorage.setItem('auth_token', token);
    localStorage.setItem('user', JSON.stringify(user));

    // Update the ApiClient with the new token
    apiClient.setToken(token);

    // Update the user state
    setUser(user);
    setLoading(false); // Mark loading as complete since we have the user
  };

  const value: AuthContextType = {
    user,
    loading,
    isAuthenticated: !!user,
    logout,
    setAuthFromSSO,
  };

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (context === undefined) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
}
