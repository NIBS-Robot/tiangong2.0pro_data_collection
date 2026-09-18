'use client';

import { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  ChevronDownIcon,
  ChevronRightIcon,
  CameraIcon,
  ChartBarIcon,
  PhotoIcon,
  MagnifyingGlassPlusIcon,
} from '@heroicons/react/24/outline';

export interface ViewData {
  overlay_image?: string;
  background_image?: string;
  stats?: {
    num_episodes: number;
    max_std: number;
    mean_std: number;
    image_shape: number[];
  };
  error?: string;
}

export interface FirstFrameVarianceData {
  views: Record<string, ViewData>;
  summary: {
    total_views: number;
    views_processed: number;
    total_episodes_requested: number;
  };
}

interface FirstFrameVarianceDisplayProps {
  data: FirstFrameVarianceData;
}

export default function FirstFrameVarianceDisplay({ data }: FirstFrameVarianceDisplayProps) {
  const [expandedViews, setExpandedViews] = useState<Set<string>>(new Set());
  const [selectedImage, setSelectedImage] = useState<{ src: string; title: string } | null>(null);

  const toggleView = (viewName: string) => {
    setExpandedViews(prev => {
      const newSet = new Set(prev);
      if (newSet.has(viewName)) {
        newSet.delete(viewName);
      } else {
        newSet.add(viewName);
      }
      return newSet;
    });
  };

  const openImageModal = (src: string, title: string) => {
    setSelectedImage({ src, title });
  };

  return (
    <>
      <div className="space-y-4">
        {/* Summary Statistics */}
        <div className="bg-blue-50 rounded-lg p-4">
          <div className="flex items-center gap-2 mb-2">
            <ChartBarIcon className="w-5 h-5 text-blue-600" />
            <h4 className="font-medium text-gray-900">Analysis Summary</h4>
          </div>
          <div className="grid grid-cols-3 gap-4 text-sm">
            <div>
              <span className="text-gray-600">Total Views:</span>
              <span className="ml-2 font-medium">{data.summary.total_views}</span>
            </div>
            <div>
              <span className="text-gray-600">Processed:</span>
              <span className="ml-2 font-medium">{data.summary.views_processed}</span>
            </div>
            <div>
              <span className="text-gray-600">Episodes:</span>
              <span className="ml-2 font-medium">{data.summary.total_episodes_requested}</span>
            </div>
          </div>
        </div>

        {/* Camera Views */}
        <div className="space-y-3">
          {Object.entries(data.views).map(([viewName, viewData]) => (
            <div key={viewName} className="border rounded-lg overflow-hidden">
              {/* View Header */}
              <button
                onClick={() => toggleView(viewName)}
                className="w-full p-3 bg-gray-50 hover:bg-gray-100 transition-colors flex items-center justify-between"
              >
                <div className="flex items-center gap-2">
                  <CameraIcon className="w-5 h-5 text-gray-600" />
                  <span className="font-medium text-gray-900">{viewName}</span>
                  {viewData.error ? (
                    <span className="px-2 py-0.5 bg-red-100 text-red-700 rounded text-xs">Error</span>
                  ) : (
                    <span className="px-2 py-0.5 bg-green-100 text-green-700 rounded text-xs">
                      {viewData.stats?.num_episodes} episodes
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  {viewData.stats && (
                    <div className="text-xs text-gray-500">
                      σ̄ = {viewData.stats.mean_std.toFixed(2)}, max = {viewData.stats.max_std.toFixed(2)}
                    </div>
                  )}
                  {expandedViews.has(viewName) ? (
                    <ChevronDownIcon className="w-4 h-4 text-gray-600" />
                  ) : (
                    <ChevronRightIcon className="w-4 h-4 text-gray-600" />
                  )}
                </div>
              </button>

              {/* Expanded Content */}
              <AnimatePresence>
                {expandedViews.has(viewName) && (
                  <motion.div
                    initial={{ height: 0 }}
                    animate={{ height: 'auto' }}
                    exit={{ height: 0 }}
                    transition={{ duration: 0.2 }}
                    className="overflow-hidden"
                  >
                    <div className="p-4 bg-white border-t">
                      {viewData.error ? (
                        <div className="text-red-600 text-sm">{viewData.error}</div>
                      ) : (
                        <div className="space-y-4">
                          {/* Statistics */}
                          {viewData.stats && (
                            <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-sm">
                              <div className="bg-gray-50 rounded p-2">
                                <div className="text-xs text-gray-500">Episodes</div>
                                <div className="font-medium">{viewData.stats.num_episodes}</div>
                              </div>
                              <div className="bg-gray-50 rounded p-2">
                                <div className="text-xs text-gray-500">Mean Std Dev</div>
                                <div className="font-medium">{viewData.stats.mean_std.toFixed(3)}</div>
                              </div>
                              <div className="bg-gray-50 rounded p-2">
                                <div className="text-xs text-gray-500">Max Std Dev</div>
                                <div className="font-medium">{viewData.stats.max_std.toFixed(3)}</div>
                              </div>
                              <div className="bg-gray-50 rounded p-2">
                                <div className="text-xs text-gray-500">Image Size</div>
                                <div className="font-medium text-xs">
                                  {viewData.stats.image_shape.slice(0, 2).join('×')}
                                </div>
                              </div>
                            </div>
                          )}

                          {/* Images */}
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                            {/* Variance Overlay */}
                            {viewData.overlay_image && (
                              <div className="space-y-2">
                                <div className="flex items-center justify-between">
                                  <label className="text-sm font-medium text-gray-700">
                                    Variance Overlay
                                  </label>
                                  <button
                                    onClick={() => openImageModal(
                                      viewData.overlay_image!,
                                      `${viewName} - Variance Overlay`
                                    )}
                                    className="p-1 hover:bg-gray-100 rounded"
                                    title="View full size"
                                  >
                                    <MagnifyingGlassPlusIcon className="w-4 h-4 text-gray-600" />
                                  </button>
                                </div>
                                <div className="relative rounded-lg overflow-hidden bg-gray-100">
                                  <img
                                    src={viewData.overlay_image}
                                    alt={`${viewName} variance overlay`}
                                    className="w-full h-auto"
                                  />
                                  <div className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-black/50 to-transparent p-2">
                                    <div className="text-white text-xs">
                                      High variance areas indicate inconsistency
                                    </div>
                                  </div>
                                </div>
                              </div>
                            )}

                            {/* Background/Reference Frame */}
                            {viewData.background_image && (
                              <div className="space-y-2">
                                <div className="flex items-center justify-between">
                                  <label className="text-sm font-medium text-gray-700">
                                    Reference Frame
                                  </label>
                                  <button
                                    onClick={() => openImageModal(
                                      viewData.background_image!,
                                      `${viewName} - Reference Frame`
                                    )}
                                    className="p-1 hover:bg-gray-100 rounded"
                                    title="View full size"
                                  >
                                    <MagnifyingGlassPlusIcon className="w-4 h-4 text-gray-600" />
                                  </button>
                                </div>
                                <div className="rounded-lg overflow-hidden bg-gray-100">
                                  <img
                                    src={viewData.background_image}
                                    alt={`${viewName} reference frame`}
                                    className="w-full h-auto"
                                  />
                                </div>
                              </div>
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          ))}
        </div>
      </div>

      {/* Full Size Image Modal */}
      <AnimatePresence>
        {selectedImage && (
          <>
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="fixed inset-0 bg-black/80 z-[100]"
              onClick={() => setSelectedImage(null)}
            />
            <motion.div
              initial={{ opacity: 0, scale: 0.9 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.9 }}
              className="fixed inset-0 flex items-center justify-center z-[101] p-4 pointer-events-none"
            >
              <div className="bg-white rounded-lg shadow-xl max-w-5xl max-h-[90vh] overflow-auto pointer-events-auto">
                <div className="sticky top-0 bg-white border-b p-3 flex items-center justify-between">
                  <h3 className="font-medium text-gray-900">{selectedImage.title}</h3>
                  <button
                    onClick={() => setSelectedImage(null)}
                    className="p-1 hover:bg-gray-100 rounded-lg"
                  >
                    ×
                  </button>
                </div>
                <div className="p-4">
                  <img
                    src={selectedImage.src}
                    alt={selectedImage.title}
                    className="w-full h-auto"
                  />
                </div>
              </div>
            </motion.div>
          </>
        )}
      </AnimatePresence>
    </>
  );
}
