'use client';

import { useState, useEffect, useCallback } from 'react';
import { useRouter } from 'next/navigation';
import { apiClient } from '@/lib/api';
import { RepoInspectionStatusResponse, DatasetSummaryMeta, DatasetSummary } from '@/types/api';
import { useToast } from '@/contexts/ToastContext';
import {
  XMarkIcon,
  ArrowPathIcon,
  ChartBarIcon,
  CheckIcon,
  ExclamationTriangleIcon,
  ChevronDownIcon,
  ChevronRightIcon,
  FolderOpenIcon,
  DocumentCheckIcon
} from '@heroicons/react/24/outline';
import { PieChart, Pie, Cell, ResponsiveContainer, Legend, Tooltip } from 'recharts';

interface RepoInspectionDialogProps {
  isOpen: boolean;
  onClose: () => void;
  repo: string;
  branch: string;
}

interface ExpandedState {
  [key: string]: boolean;
}

interface CustomLegendEntry {
  payload?: {
    value?: number;
    percent?: number;
    [key: string]: unknown;
  };
}

const QUALITY_COLORS = {
  'smooth': '#10b981',     // Green - good quality
  'corrected': '#f59e0b',  // Amber - corrected/medium quality
  'fail': '#ef4444',       // Red - failed
  'n/a': '#9ca3af',        // Gray - not applicable
  'abort': '#8b5cf6',      // Purple - aborted
  'unknown': '#6b7280'     // Dark Gray - fallback
};

const REVIEW_COLORS = {
  'reviewed': '#3b82f6',
  'not_reviewed': '#e5e7eb'
};

export default function RepoInspectionDialog({
  isOpen,
  onClose,
  repo,
  branch,
}: RepoInspectionDialogProps) {
  const router = useRouter();
  const { showToast } = useToast();
  const [status, setStatus] = useState<RepoInspectionStatusResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [polling, setPolling] = useState(false);
  const [summary, setSummary] = useState<DatasetSummaryMeta | null>(null);
  const [expanded, setExpanded] = useState<ExpandedState>({});

  // Check current status when dialog opens
  useEffect(() => {
    if (isOpen) {
      checkCurrentStatus();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isOpen, repo, branch]);

  const checkCurrentStatus = async () => {
    try {
      const statusResponse = await apiClient.getRepoInspectionStatus(repo, branch, 'dataset_summary');
      setStatus(statusResponse);

      if (statusResponse.status === 'completed') {
        // Try to load the summary
        loadSummary();
      } else if (statusResponse.status === 'running' || statusResponse.status === 'pending') {
        // Start polling for updates
        startPolling();
      }
    } catch (error) {
      console.error('Failed to check status:', error);
    }
  };

  const loadSummary = async () => {
    try {
      const summaryData = await apiClient.getDatasetSummary(repo, branch);
      setSummary(summaryData);
    } catch (error) {
      console.error('Failed to load summary:', error);
    }
  };

  const startPolling = useCallback(() => {
    if (!polling) {
      setPolling(true);
      const pollInterval = setInterval(async () => {
        try {
          const statusResponse = await apiClient.getRepoInspectionStatus(repo, branch, 'dataset_summary');
          setStatus(statusResponse);

          if (statusResponse.status === 'completed' || statusResponse.status === 'failed') {
            clearInterval(pollInterval);
            setPolling(false);

            if (statusResponse.status === 'completed') {
              loadSummary();
              showToast('success', 'Summary Complete', 'Repository summary has been generated successfully');
            } else {
              showToast('error', 'Summary Failed', statusResponse.message || 'Repository summary generation failed');
            }
          }
        } catch (error) {
          console.error('Polling error:', error);
          clearInterval(pollInterval);
          setPolling(false);
        }
      }, 2000); // Poll every 2 seconds

      // Clean up on unmount
      return () => {
        clearInterval(pollInterval);
        setPolling(false);
      };
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [polling, repo, branch, showToast]);

  const startInspection = async (forceRecompute = false) => {
    setLoading(true);
    try {
      await apiClient.computeRepoInspection({
        repo,
        branch,
        inspection_type: 'dataset_summary',
        force_recompute: forceRecompute,
      });

      showToast('info', 'Summary Started', 'Repository summary generation has been started');
      startPolling();
    } catch (error) {
      console.error('Failed to start inspection:', error);
      showToast('error', 'Failed to Start', 'Could not start repository summary generation');
    } finally {
      setLoading(false);
    }
  };

  const toggleExpanded = (datasetId: string) => {
    setExpanded(prev => ({
      ...prev,
      [datasetId]: !prev[datasetId]
    }));
  };

  const navigateToDataset = (datasetPath: string) => {
    // Close the dialog and navigate to the dataset
    onClose();
    router.push(`/dataset/${datasetPath}`);
  };

  const getStatusIcon = () => {
    if (!status) return null;

    switch (status.status) {
      case 'completed':
        return <CheckIcon className="w-5 h-5 text-green-500" />;
      case 'running':
      case 'pending':
        return <ArrowPathIcon className="w-5 h-5 text-blue-500 animate-spin" />;
      case 'failed':
        return <ExclamationTriangleIcon className="w-5 h-5 text-red-500" />;
      default:
        return null;
    }
  };

  const formatDuration = (seconds: number | undefined) => {
    if (!seconds) return '';
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}m ${secs}s`;
  };

  const prepareQualityData = (qualityDistribution: Record<string, number>) => {
    return Object.entries(qualityDistribution).map(([name, value]) => ({
      name: name.charAt(0).toUpperCase() + name.slice(1),
      value,
      color: QUALITY_COLORS[name.toLowerCase() as keyof typeof QUALITY_COLORS] || QUALITY_COLORS.unknown
    }));
  };

  const prepareReviewData = (dataset: DatasetSummary) => {
    const reviewedCount = Math.round((dataset.episode_review_percentage / 100) * dataset.total_episodes);
    const notReviewedCount = dataset.total_episodes - reviewedCount;

    return [
      { name: 'Reviewed', value: reviewedCount, color: REVIEW_COLORS.reviewed },
      { name: 'Not Reviewed', value: notReviewedCount, color: REVIEW_COLORS.not_reviewed }
    ];
  };

  const calculateTotalStats = (datasets: DatasetSummary[]) => {
    const totalEpisodes = datasets.reduce((sum, d) => sum + d.total_episodes, 0);
    const totalFrames = datasets.reduce((sum, d) => sum + d.total_frames, 0);
    const totalReviewed = datasets.reduce((sum, d) =>
      sum + Math.round((d.episode_review_percentage / 100) * d.total_episodes), 0
    );
    const avgReviewPercentage = totalEpisodes > 0
      ? (totalReviewed / totalEpisodes * 100).toFixed(1)
      : '0';

    return { totalEpisodes, totalFrames, totalReviewed, avgReviewPercentage };
  };

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50">
      <div className="bg-white rounded-lg shadow-xl max-w-6xl w-full mx-4 max-h-[90vh] overflow-hidden flex flex-col">
        {/* Header */}
        <div className="px-6 py-4 border-b border-gray-200 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <ChartBarIcon className="w-6 h-6 text-gray-600" />
            <div>
              <h2 className="text-xl font-semibold text-gray-900">Repository Summary</h2>
              <p className="text-sm text-gray-500">{repo} / {branch}</p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="text-gray-400 hover:text-gray-600"
          >
            <XMarkIcon className="w-6 h-6" />
          </button>
        </div>

        {/* Content */}
        <div className="flex-1 overflow-y-auto p-6">
          {/* Status Display */}
          {status && status.status !== 'completed' && (
            <div className="mb-6 p-4 bg-gray-50 rounded-lg">
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center gap-2">
                  {getStatusIcon()}
                  <span className="font-medium capitalize">{status.status}</span>
                </div>
                {status.elapsed_seconds && (
                  <span className="text-sm text-gray-500">
                    Duration: {formatDuration(status.elapsed_seconds)}
                  </span>
                )}
              </div>

              {status.message && (
                <p className="text-sm text-gray-600 mb-2">{status.message}</p>
              )}

              {status.progress !== undefined && status.status === 'running' && (
                <div className="w-full bg-gray-200 rounded-full h-2">
                  <div
                    className="bg-blue-500 h-2 rounded-full transition-all duration-300"
                    style={{ width: `${status.progress}%` }}
                  />
                </div>
              )}

              {(status.total_datasets || status.completed_datasets) && (
                <div className="mt-2 text-sm text-gray-600">
                  Datasets: {status.completed_datasets || 0} / {status.total_datasets || 0}
                  {status.failed_datasets ? ` (${status.failed_datasets} failed)` : ''}
                </div>
              )}
            </div>
          )}

          {/* Summary Display */}
          {summary && (
            <div className="space-y-4">
              {/* Overview Stats */}
              {(() => {
                const stats = calculateTotalStats(summary.datasets || []);
                return (
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
                    <div className="bg-blue-50 p-4 rounded-lg">
                      <p className="text-sm text-blue-600">Total Datasets</p>
                      <p className="text-2xl font-bold text-blue-900">{summary.datasets?.length || 0}</p>
                    </div>
                    <div className="bg-green-50 p-4 rounded-lg">
                      <p className="text-sm text-green-600">Total Episodes</p>
                      <p className="text-2xl font-bold text-green-900">{stats.totalEpisodes}</p>
                    </div>
                    <div className="bg-purple-50 p-4 rounded-lg">
                      <p className="text-sm text-purple-600">Total Frames</p>
                      <p className="text-2xl font-bold text-purple-900">{stats.totalFrames.toLocaleString()}</p>
                    </div>
                    <div className="bg-orange-50 p-4 rounded-lg">
                      <p className="text-sm text-orange-600">Review Rate</p>
                      <p className="text-2xl font-bold text-orange-900">{stats.avgReviewPercentage}%</p>
                    </div>
                  </div>
                );
              })()}

              {/* Skills Summary Section */}
              {summary.skills && Object.keys(summary.skills).length > 0 && (
                <div className="mb-6">
                  <h3 className="text-lg font-medium text-gray-900 mb-3">Skills Summary</h3>
                  <div className="bg-gray-50 rounded-lg p-4">
                    <div className="grid grid-cols-1 gap-2 max-h-96 overflow-y-auto">
                      {Object.entries(summary.skills)
                        .sort((a, b) => b[1].num_of_frames - a[1].num_of_frames) // Sort by frame count descending
                        .map(([skillName, skillData]) => (
                          <div key={skillName} className="bg-white p-3 rounded border border-gray-200 hover:border-blue-300 transition-colors">
                            <div className="flex items-center justify-between">
                              <div className="flex-1 min-w-0">
                                <p className="font-medium text-gray-900 truncate" title={skillName}>
                                  {skillName}
                                </p>
                              </div>
                              <div className="flex items-center gap-4 ml-4 text-sm text-gray-600">
                                <div className="text-right">
                                  <p className="font-semibold text-blue-600">{skillData.episode_nums}</p>
                                  <p className="text-xs text-gray-500">episodes</p>
                                </div>
                                <div className="text-right">
                                  <p className="font-semibold text-green-600">{skillData.num_of_frames.toLocaleString()}</p>
                                  <p className="text-xs text-gray-500">frames</p>
                                </div>
                              </div>
                            </div>
                          </div>
                        ))}
                    </div>
                    <div className="mt-3 pt-3 border-t border-gray-200 text-sm text-gray-600">
                      <p className="font-medium">Total: {Object.keys(summary.skills).length} unique skills</p>
                    </div>
                  </div>
                </div>
              )}

              {/* Dataset List */}
              <div>
                <h3 className="text-lg font-medium text-gray-900 mb-3">Datasets</h3>
                <div className="space-y-2">
                  {summary.datasets?.map((dataset, index) => (
                    <div key={dataset.path || `dataset-${index}`} className="border border-gray-200 rounded-lg overflow-hidden">
                      {/* Dataset Header - Clickable */}
                      <div className="bg-white hover:bg-gray-50 transition-colors">
                        <div className="flex items-center p-4">
                          <button
                            onClick={() => toggleExpanded(dataset.path)}
                            className="mr-3 text-gray-500 hover:text-gray-700"
                          >
                            {expanded[dataset.path] ?
                              <ChevronDownIcon className="w-5 h-5" /> :
                              <ChevronRightIcon className="w-5 h-5" />
                            }
                          </button>

                          <button
                            onClick={() => navigateToDataset(dataset.path)}
                            className="flex-1 flex items-center justify-between hover:text-blue-600 transition-colors"
                          >
                            <div className="flex items-center gap-3">
                              <FolderOpenIcon className="w-5 h-5 text-blue-500" />
                              <span className="font-medium text-left">{dataset.name || dataset.path}</span>
                            </div>

                            <div className="flex items-center gap-4 text-sm text-gray-500">
                              <span className="flex items-center gap-1">
                                <DocumentCheckIcon className="w-4 h-4" />
                                {dataset.total_episodes} episodes
                              </span>
                              <span className="flex items-center gap-1">
                                Review: {dataset.episode_review_percentage.toFixed(1)}%
                              </span>
                            </div>
                          </button>
                        </div>
                      </div>

                      {/* Expandable Content */}
                      {expanded[dataset.path] && (
                        <div className="border-t border-gray-200 bg-gray-50 p-4">
                          <div className="grid md:grid-cols-2 gap-6">
                            {/* Episode Quality Distribution */}
                            <div>
                              <h4 className="text-sm font-medium text-gray-700 mb-2">Episode Quality Distribution</h4>
                              {Object.keys(dataset.episode_quality_distribution || {}).length > 0 ? (
                                <ResponsiveContainer width="100%" height={250}>
                                  <PieChart>
                                    <Pie
                                      data={prepareQualityData(dataset.episode_quality_distribution)}
                                      cx="50%"
                                      cy="45%"
                                      labelLine={false}
                                      outerRadius={70}
                                      fill="#8884d8"
                                      dataKey="value"
                                    >
                                      {prepareQualityData(dataset.episode_quality_distribution).map((entry, index) => (
                                        <Cell key={`quality-cell-${dataset.path}-${index}`} fill={entry.color} />
                                      ))}
                                    </Pie>
                                    <Tooltip
                                      formatter={(value: number, name: string) => [
                                        `${value} episodes`,
                                        name
                                      ]}
                                    />
                                    <Legend
                                      verticalAlign="bottom"
                                      height={36}
                                      formatter={(value: string, entry: CustomLegendEntry) =>
                                        `${value}: ${entry.payload?.value || 0} (${((entry.payload?.percent || 0) * 100).toFixed(1)}%)`
                                      }
                                    />
                                  </PieChart>
                                </ResponsiveContainer>
                              ) : (
                                <p className="text-gray-500 text-sm">No quality data available</p>
                              )}
                            </div>

                            {/* Review Status */}
                            <div>
                              <h4 className="text-sm font-medium text-gray-700 mb-2">Review Status</h4>
                              <ResponsiveContainer width="100%" height={250}>
                                <PieChart>
                                  <Pie
                                    data={prepareReviewData(dataset)}
                                    cx="50%"
                                    cy="45%"
                                    labelLine={false}
                                    outerRadius={70}
                                    fill="#8884d8"
                                    dataKey="value"
                                  >
                                    {prepareReviewData(dataset).map((entry, index) => (
                                      <Cell key={`review-cell-${dataset.path}-${index}`} fill={entry.color} />
                                    ))}
                                  </Pie>
                                  <Tooltip
                                    formatter={(value: number, name: string) => [
                                      `${value} episodes`,
                                      name
                                    ]}
                                  />
                                  <Legend
                                    verticalAlign="bottom"
                                    height={36}
                                    formatter={(value: string, entry: CustomLegendEntry) =>
                                      `${value}: ${entry.payload?.value || 0} (${((entry.payload?.percent || 0) * 100).toFixed(1)}%)`
                                    }
                                  />
                                </PieChart>
                              </ResponsiveContainer>
                            </div>
                          </div>

                          {/* Additional Stats */}
                          <div className="mt-4 pt-4 border-t border-gray-200">
                            <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
                              <div>
                                <p className="text-gray-600">Dataset Path</p>
                                <p className="font-medium text-xs">{dataset.path}</p>
                              </div>
                              <div>
                                <p className="text-gray-600">Total Episodes</p>
                                <p className="font-medium">{dataset.total_episodes}</p>
                              </div>
                              <div>
                                <p className="text-gray-600">Total Frames</p>
                                <p className="font-medium">{dataset.total_frames.toLocaleString()}</p>
                              </div>
                              <div>
                                <p className="text-gray-600">Review Percentage</p>
                                <p className="font-medium">{dataset.episode_review_percentage.toFixed(1)}%</p>
                              </div>
                            </div>
                          </div>
                        </div>
                      )}
                    </div>
                  ))}
                </div>

                {(!summary.datasets || summary.datasets.length === 0) && (
                  <div className="text-center py-8 text-gray-500">
                    No datasets found in this repository/branch
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Empty State */}
          {!status && !summary && (
            <div className="text-center py-12">
              <ChartBarIcon className="mx-auto h-12 w-12 text-gray-400" />
              <h3 className="mt-2 text-sm font-medium text-gray-900">No summary available</h3>
              <p className="mt-1 text-sm text-gray-500">
                Generate a summary to see dataset statistics
              </p>
              <div className="mt-6">
                <button
                  onClick={() => startInspection(false)}
                  disabled={loading}
                  className="px-4 py-2 bg-blue-600 text-white rounded-md hover:bg-blue-700 disabled:bg-gray-400"
                >
                  Generate Summary
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="px-6 py-4 border-t border-gray-200 flex justify-between">
          <div></div>
          <div className="flex gap-2">
            {(!status || status.status === 'idle' || status.status === 'failed') && !summary && (
              <button
                onClick={() => startInspection(false)}
                disabled={loading}
                className="px-4 py-2 bg-green-600 text-white rounded-md hover:bg-green-700 disabled:bg-gray-400"
              >
                {loading ? 'Starting...' : 'Generate Summary'}
              </button>
            )}
            {status?.status === 'completed' && summary && (
              <button
                onClick={() => startInspection(true)}
                disabled={loading}
                className="px-4 py-2 bg-orange-600 text-white rounded-md hover:bg-orange-700 disabled:bg-gray-400"
              >
                {loading ? 'Starting...' : 'Regenerate'}
              </button>
            )}
            <button
              onClick={onClose}
              className="px-4 py-2 bg-gray-300 text-gray-700 rounded-md hover:bg-gray-400"
            >
              Close
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
