'use client';

import React, { createContext, useContext, useEffect, useState } from 'react';

interface ReviewModeContextType {
  isReviewMode: boolean;
  toggleReviewMode: () => void;
}

const ReviewModeContext = createContext<ReviewModeContextType | undefined>(undefined);

export function ReviewModeProvider({ children }: { children: React.ReactNode }) {
  const [isReviewMode, setIsReviewMode] = useState(false);

  useEffect(() => {
    const saved = localStorage.getItem('dataset-review-mode');
    if (saved !== null) {
      setIsReviewMode(saved === 'true');
    }
  }, []);

  const toggleReviewMode = () => {
    const newMode = !isReviewMode;
    setIsReviewMode(newMode);
    localStorage.setItem('dataset-review-mode', newMode.toString());
  };

  const value: ReviewModeContextType = {
    isReviewMode,
    toggleReviewMode,
  };

  return <ReviewModeContext.Provider value={value}>{children}</ReviewModeContext.Provider>;
}

export function useReviewMode() {
  const context = useContext(ReviewModeContext);
  if (context === undefined) {
    throw new Error('useReviewMode must be used within a ReviewModeProvider');
  }
  return context;
}
