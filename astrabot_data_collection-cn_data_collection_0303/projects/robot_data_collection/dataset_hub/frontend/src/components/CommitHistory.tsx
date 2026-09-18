'use client';

import { useState, useEffect } from 'react';
import { CommitInfo } from '@/types/api';
import { apiClient } from '@/lib/api';
import {
  ClockIcon,
  HashtagIcon,
  ArrowPathIcon,
  CheckCircleIcon,
  CodeBracketIcon
} from '@heroicons/react/24/outline';

interface CommitHistoryProps {
  branchName: string;
  datasetPath: string; // includes repo as first segment
}

export default function CommitHistory({ branchName, datasetPath }: CommitHistoryProps) {
  const [commits, setCommits] = useState<CommitInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedCommit, setSelectedCommit] = useState<CommitInfo | null>(null);

  const fetchCommitHistory = async () => {
    setLoading(true);
    setError(null);
    try {
      const repo = datasetPath.split('/')[0] || '';
      const response = await apiClient.getCommitHistory(repo, branchName, datasetPath, 50);
      setCommits(response.commits);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load commit history');
      setCommits([]);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (branchName && datasetPath) {
      fetchCommitHistory();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [branchName, datasetPath]);

  const formatDate = (dateString?: string) => {
    if (!dateString) return 'Unknown date';

    try {
      const date = new Date(dateString);

      // Check if date is valid
      if (isNaN(date.getTime())) {
        return 'Invalid date';
      }

      // Check if date is Unix epoch (likely an error)
      if (date.getFullYear() < 1980) {
        return 'Date not available';
      }

      return new Intl.DateTimeFormat('en-US', {
        month: 'short',
        day: 'numeric',
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit'
      }).format(date);
    } catch (error) {
      console.error('Error formatting date:', dateString, error);
      return 'Unknown date';
    }
  };

  const formatCommitId = (id: string) => {
    return id.substring(0, 8);
  };


  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="flex items-center gap-2 text-gray-500">
          <ArrowPathIcon className="w-5 h-5 animate-spin" />
          <span>Loading commit history...</span>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="text-red-600 text-center">
          <p className="font-medium">Error loading commit history</p>
          <p className="text-sm mt-1">{error}</p>
          <button
            onClick={fetchCommitHistory}
            className="mt-4 px-4 py-2 bg-blue-600 text-white rounded-md hover:bg-blue-700 text-sm"
          >
            Retry
          </button>
        </div>
      </div>
    );
  }

  if (commits.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center h-64 text-gray-500">
        <ClockIcon className="w-12 h-12 mb-3 text-gray-400" />
        <p className="text-lg font-medium">No commits found</p>
        <p className="text-sm mt-1">No commits have been made to this dataset yet.</p>
      </div>
    );
  }

  return (
    <div className="flex h-full">
      {/* Commit List */}
      <div className={`${selectedCommit ? 'w-1/2' : 'w-full'} border-r border-gray-200 overflow-y-auto`}>
        <div className="p-4">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-lg font-semibold text-gray-900">Commit History</h3>
            <button
              onClick={fetchCommitHistory}
              className="p-2 text-gray-500 hover:text-gray-700 hover:bg-gray-100 rounded-md"
              title="Refresh"
            >
              <ArrowPathIcon className="w-4 h-4" />
            </button>
          </div>

          <div className="space-y-2">
            {commits.map((commit) => (
              <div
                key={commit.id}
                onClick={() => setSelectedCommit(commit)}
                className={`p-3 border rounded-lg cursor-pointer transition-colors ${
                  selectedCommit?.id === commit.id
                    ? 'border-blue-500 bg-blue-50'
                    : 'border-gray-200 hover:border-gray-300 hover:bg-gray-50'
                }`}
              >
                <div className="flex items-start justify-between">
                  <div className="flex-1 min-w-0">
                    <p className="font-medium text-gray-900 truncate">
                      {commit.message}
                    </p>
                    <div className="flex items-center gap-4 mt-2 text-xs text-gray-500">
                      <div className="flex items-center gap-1">
                        <HashtagIcon className="w-3 h-3" />
                        <span className="font-mono">{formatCommitId(commit.id)}</span>
                      </div>
                      <div className="flex items-center gap-1">
                        <ClockIcon className="w-3 h-3" />
                        <span>{formatDate(commit.creation_date)}</span>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Commit type and metadata badges */}
                <div className="flex flex-wrap gap-1 mt-2">
                  {/* Always show commit type */}
                  {commit.metadata?.reviewer ? (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs font-medium bg-green-100 text-green-800">
                      <CheckCircleIcon className="w-3 h-3" />
                      Review by {commit.metadata.reviewer}
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs font-medium bg-gray-100 text-gray-700">
                      <CodeBracketIcon className="w-3 h-3" />
                      Commit
                    </span>
                  )}
                  {commit.metadata?.updated_episodes && (
                    <span className="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-blue-100 text-blue-800">
                      {commit.metadata.updated_episodes} episodes
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Commit Details Panel */}
      {selectedCommit && (
        <div className="w-1/2 overflow-y-auto">
          <div className="p-4">
            <div className="flex items-center justify-between mb-4">
              <h3 className="text-lg font-semibold text-gray-900">Commit Details</h3>
              <button
                onClick={() => setSelectedCommit(null)}
                className="text-gray-400 hover:text-gray-600"
              >
                ×
              </button>
            </div>

            <div className="space-y-4">
              {/* Commit ID */}
              <div>
                <label className="block text-xs font-medium text-gray-500 uppercase tracking-wider mb-1">
                  Commit ID
                </label>
                <p className="font-mono text-sm text-gray-900">{selectedCommit.id}</p>
              </div>

              {/* Message */}
              <div>
                <label className="block text-xs font-medium text-gray-500 uppercase tracking-wider mb-1">
                  Message
                </label>
                <p className="text-sm text-gray-900 whitespace-pre-wrap">{selectedCommit.message}</p>
              </div>

              {/* Date */}
              <div>
                <label className="block text-xs font-medium text-gray-500 uppercase tracking-wider mb-1">
                  Date
                </label>
                <p className="text-sm text-gray-900">{formatDate(selectedCommit.creation_date)}</p>
              </div>

              {/* Commit Type */}
              <div>
                <label className="block text-xs font-medium text-gray-500 uppercase tracking-wider mb-1">
                  Type
                </label>
                <div className="flex items-center gap-2">
                  {selectedCommit.metadata?.reviewer ? (
                    <span className="inline-flex items-center gap-1 px-3 py-1 rounded-md text-sm font-medium bg-green-100 text-green-800">
                      <CheckCircleIcon className="w-4 h-4" />
                      Review Commit
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 px-3 py-1 rounded-md text-sm font-medium bg-gray-100 text-gray-700">
                      <CodeBracketIcon className="w-4 h-4" />
                      Regular Commit
                    </span>
                  )}
                </div>
              </div>

              {/* Metadata */}
              {selectedCommit.metadata && Object.keys(selectedCommit.metadata).length > 0 && (
                <div>
                  <label className="block text-xs font-medium text-gray-500 uppercase tracking-wider mb-1">
                    Details
                  </label>
                  <div className="bg-gray-50 rounded-md p-3">
                    <dl className="space-y-2">
                      {selectedCommit.metadata.reviewer && (
                        <div className="flex justify-between">
                          <dt className="text-sm font-medium text-gray-600">Reviewer:</dt>
                          <dd className="text-sm text-gray-900">{selectedCommit.metadata.reviewer}</dd>
                        </div>
                      )}
                      {selectedCommit.metadata.updated_episodes && (
                        <div className="flex justify-between">
                          <dt className="text-sm font-medium text-gray-600">Episodes Updated:</dt>
                          <dd className="text-sm text-gray-900">{selectedCommit.metadata.updated_episodes}</dd>
                        </div>
                      )}
                      {selectedCommit.metadata.branch && (
                        <div className="flex justify-between">
                          <dt className="text-sm font-medium text-gray-600">Branch:</dt>
                          <dd className="text-sm text-gray-900">{selectedCommit.metadata.branch}</dd>
                        </div>
                      )}
                      {selectedCommit.metadata.commit_id && (
                        <div className="flex justify-between">
                          <dt className="text-sm font-medium text-gray-600">Commit ID:</dt>
                          <dd className="text-sm text-gray-900 font-mono text-xs">{selectedCommit.metadata.commit_id}</dd>
                        </div>
                      )}
                      {/* Show any other metadata fields */}
                      {Object.entries(selectedCommit.metadata)
                        .filter(([key]) => !['reviewer', 'updated_episodes', 'branch', 'commit_id'].includes(key))
                        .map(([key, value]) => (
                          <div key={key} className="flex justify-between">
                            <dt className="text-sm font-medium text-gray-600">{key}:</dt>
                            <dd className="text-sm text-gray-900">{String(value)}</dd>
                          </div>
                        ))
                      }
                    </dl>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
