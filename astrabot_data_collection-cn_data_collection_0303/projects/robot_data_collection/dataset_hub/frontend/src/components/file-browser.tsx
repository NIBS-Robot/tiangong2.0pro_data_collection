'use client';

import { useState, useEffect } from 'react';
import { useRouter } from 'next/navigation';
import { FileObject, DirectoryListingResponse, BranchInfo, RepoInfo } from '@/types/api';
import { apiClient } from '@/lib/api';
import BranchCreateDialog from './BranchCreateDialog';
import RepoInspectionDialog from './RepoInspectionDialog';
import { useToast } from '@/contexts/ToastContext';
import {
  FolderIcon,
  DocumentIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  HomeIcon,
  ArrowPathIcon,
  Square2StackIcon,
  ChartBarIcon
} from '@heroicons/react/24/outline';
import DatasetIcon from '@/components/icons/DatasetIcon';
import FilePreviewModal from '@/components/FilePreviewModal';

interface FileBrowserProps {
  initialPath?: string;
  // Constrain navigation to this absolute prefix if provided
  basePath?: string;
}

export default function FileBrowser({ initialPath = '', basePath }: FileBrowserProps) {
  const router = useRouter();
  const { showToast } = useToast();
  const [currentPath, setCurrentPath] = useState(initialPath);
  const [repos, setRepos] = useState<RepoInfo[]>([]);
  const [selectedRepo, setSelectedRepo] = useState<string>('');
  const [files, setFiles] = useState<FileObject[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<string[]>([initialPath]);
  const [historyIndex, setHistoryIndex] = useState(0);
  const [showBranchDialog, setShowBranchDialog] = useState(false);
  const [selectedBranchForFork, setSelectedBranchForFork] = useState<string>('main');
  const [hoveredBranch, setHoveredBranch] = useState<string | null>(null);
  const [previewFile, setPreviewFile] = useState<FileObject | null>(null);
  const [showRepoInspection, setShowRepoInspection] = useState(false);
  const [currentBranch, setCurrentBranch] = useState<string>('main');

  const clampToBase = (path: string) => {
    if (!basePath) return path;
    return path.startsWith(basePath) ? path : basePath;
  };

  const relativeFromBase = (path: string) => {
    if (!basePath) return path;
    if (path === basePath) return '';
    return path.startsWith(basePath + '/') ? path.slice(basePath.length + 1) : '';
  };

  const fetchDirectory = async (path: string) => {
    setLoading(true);
    setError(null);
    try {
      const safePath = clampToBase(path);
      const response: DirectoryListingResponse = await apiClient.listDirectory(safePath);
      setFiles(response.objects);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load directory');
      setFiles([]);
    } finally {
      setLoading(false);
    }
  };

  const navigateTo = (path: string) => {
    const safePath = clampToBase(path);
    setCurrentPath(safePath);

    // Update history
    const newHistory = history.slice(0, historyIndex + 1);
    newHistory.push(safePath);
    setHistory(newHistory);
    setHistoryIndex(newHistory.length - 1);
  };

  const goBack = () => {
    if (historyIndex > 0) {
      const newIndex = historyIndex - 1;
      setHistoryIndex(newIndex);
      setCurrentPath(history[newIndex]);
    }
  };

  const goForward = () => {
    if (historyIndex < history.length - 1) {
      const newIndex = historyIndex + 1;
      setHistoryIndex(newIndex);
      setCurrentPath(history[newIndex]);
    }
  };

  const goHome = () => {
    if (basePath) {
      navigateTo(basePath);
    } else if (selectedRepo) {
      navigateTo(selectedRepo);
    } else {
      navigateTo('');
    }
  };

  const refresh = () => {
    fetchDirectory(currentPath);
  };

  const formatFileSize = (bytes: number): string => {
    const sizes = ['B', 'KB', 'MB', 'GB'];
    if (bytes === 0) return '0 B';
    const i = Math.floor(Math.log(bytes) / Math.log(1024));
    return `${Math.round(bytes / Math.pow(1024, i) * 100) / 100} ${sizes[i]}`;
  };

  const formatDate = (dateString: string): string => {
    return new Date(dateString).toLocaleDateString();
  };

  // Helpers to manage repo-aware paths (UI uses repo-relative paths)
  const effectiveRepo = () => {
    if (basePath) return basePath.split('/')[0];
    return selectedRepo;
  };

  const stripRepo = (p: string) => {
    const repo = effectiveRepo();
    if (repo && p.startsWith(repo + '/')) return p.slice(repo.length + 1);
    if (repo && p === repo) return '';
    return p;
  };

  const withRepo = (p: string) => {
    const repo = effectiveRepo();
    if (!repo) return p;
    const rel = p.startsWith(repo + '/') ? p.slice(repo.length + 1) : p;
    return rel ? `${repo}/${rel}` : repo;
  };

  const handleFileClick = (file: FileObject) => {
    if (file.is_directory && !file.is_dataset) {
      // When navigating to a subdirectory, construct the full path
      // file.path might be relative, so we need to combine it with current path
      const fullPath = currentPath ? `${currentPath}/${file.name}` : file.name;

      // If we're at the repo root level, track the branch we're entering
      if (currentPath === selectedRepo && file.is_directory) {
        setCurrentBranch(file.name);
      }

      navigateTo(fullPath);
    } else if (file.is_dataset) {
      // Navigate to dataset detail page with repo + relative path
      const repo = effectiveRepo();
      const rel = stripRepo(file.path);
      router.push(`/dataset/${repo}/${rel}`);
    } else {
      // For files, open preview modal with full repo-scoped path
      const fullPath = withRepo(file.path);
      setPreviewFile({ ...file, path: fullPath });
    }
  };

  const handleForkBranch = (branchName: string, e: React.MouseEvent) => {
    e.stopPropagation(); // Prevent triggering the file click
    setSelectedBranchForFork(branchName);
    setShowBranchDialog(true);
  };

  const handleBranchCreated = (branch: BranchInfo) => {
    // Show success toast
    showToast('success', 'Branch Created', `Successfully created branch "${branch.id}"`);

    // Navigate to root to see the new branch
    if (currentPath !== '') {
      navigateTo('');
    } else {
      // Already at root, just refresh
      fetchDirectory('');
    }
  };

  useEffect(() => {
    // Derive repo from constrained basePath
    if (basePath) {
      const parts = basePath.split('/');
      const repo = parts[0];
      if (repo && selectedRepo !== repo) {
        setSelectedRepo(repo);
      }
      // If basePath includes branch, set it
      if (parts.length > 1) {
        setCurrentBranch(parts[1]);
      }
    }
  }, [basePath, selectedRepo]);

  useEffect(() => {
    // Only enable repo selection when not constrained by basePath
    if (!basePath) {
      (async () => {
        try {
          const res = await apiClient.listRepositories();
          setRepos(res.repos);
          const stored = typeof window !== 'undefined' ? localStorage.getItem('selectedRepo') : null;
          const initial = stored && res.repos.find(r => r.id === stored) ? stored : (res.repos[0]?.id || '');
          if (initial && selectedRepo !== initial) {
            setSelectedRepo(initial);
            if (!currentPath) {
              setCurrentPath(initial);
              setHistory([initial]);
              setHistoryIndex(0);
            }
          }
        } catch {
          // non-fatal; file listing may still work without repo API
        }
      })();
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [basePath]);

  useEffect(() => {
    // If constrained, clamp current path on mount/basePath changes
    if (basePath && !currentPath.startsWith(basePath)) {
      setCurrentPath(basePath);
      setHistory([basePath]);
      setHistoryIndex(0);
      fetchDirectory(basePath);
      return;
    }

    // Try to extract branch from current path
    if (selectedRepo && currentPath.startsWith(selectedRepo + '/')) {
      const relativePath = currentPath.slice(selectedRepo.length + 1);
      const branch = relativePath.split('/')[0];
      if (branch && branch !== currentBranch) {
        setCurrentBranch(branch);
      }
    }

    fetchDirectory(currentPath);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentPath, basePath]);

  return (
    <div className="w-full h-full flex flex-col bg-white border border-gray-200 rounded-lg overflow-hidden">
      {/* Toolbar */}
      <div className="flex items-center gap-2 p-4 bg-gray-50 border-b border-gray-200">
        <button
          onClick={goBack}
          disabled={historyIndex <= 0}
          className="p-2 rounded-md hover:bg-gray-200 disabled:opacity-50 disabled:hover:bg-gray-50"
        >
          <ChevronLeftIcon className="w-5 h-5" />
        </button>
        <button
          onClick={goForward}
          disabled={historyIndex >= history.length - 1}
          className="p-2 rounded-md hover:bg-gray-200 disabled:opacity-50 disabled:hover:bg-gray-50"
        >
          <ChevronRightIcon className="w-5 h-5" />
        </button>
        <button
          onClick={goHome}
          className="p-2 rounded-md hover:bg-gray-200"
        >
          <HomeIcon className="w-5 h-5" />
        </button>
        <button
          onClick={refresh}
          className="p-2 rounded-md hover:bg-gray-200"
        >
          <ArrowPathIcon className={`w-5 h-5 ${loading ? 'animate-spin' : ''}`} />
        </button>

        {/* Repo Inspection Button - only show when we have a repo and branch selected */}
        {selectedRepo && currentBranch && (
          <button
            onClick={() => setShowRepoInspection(true)}
            className="p-2 rounded-md hover:bg-gray-200 text-blue-600 hover:text-blue-800"
            title="Repository Inspection"
          >
            <ChartBarIcon className="w-5 h-5" />
          </button>
        )}

        {/* Repo selector (only when not constrained) */}
        {!basePath && (
          <div className="ml-2">
            <label className="sr-only" htmlFor="repo-select">Repository</label>
            <select
              id="repo-select"
              value={selectedRepo}
              onChange={(e) => {
                const repo = e.target.value;
                setSelectedRepo(repo);
                if (typeof window !== 'undefined') localStorage.setItem('selectedRepo', repo);
                setCurrentPath(repo);
                setHistory([repo]);
                setHistoryIndex(0);
              }}
              className="px-2 py-1 text-sm border border-gray-300 rounded-md bg-white"
            >
              {repos.map((r) => (
                <option key={r.id} value={r.id}>{r.id}</option>
              ))}
            </select>
          </div>
        )}

        {/* Path breadcrumb */}
        <div className="flex-1 ml-4">
          <div className="text-sm text-gray-600">
            {basePath ? (
              <>
                <span className="text-gray-500">/{basePath}</span>
                {relativeFromBase(currentPath) && <span>/{relativeFromBase(currentPath)}</span>}
              </>
            ) : (
              <>/{currentPath}</>
            )}
          </div>
        </div>
      </div>

      {/* File list */}
      <div className="flex-1 overflow-auto">
        {error ? (
          <div className="p-4 text-red-600 bg-red-50 border-b border-red-200">
            Error: {error}
          </div>
        ) : null}

        {loading ? (
          <div className="p-4 text-gray-500">
            Loading...
          </div>
        ) : (
          <div className="divide-y divide-gray-200">
            {files.map((file) => (
              <div
                key={file.path}
                onClick={() => handleFileClick(file)}
                className={`flex items-center gap-3 p-3 hover:bg-gray-50 ${
                  file.is_dataset ? 'cursor-pointer' :
                  file.is_directory ? 'cursor-pointer' :
                  'cursor-pointer'
                }`}
              >
                <div className="flex-shrink-0">
                  {file.is_dataset ? (
                    <DatasetIcon size={20} />
                  ) : file.is_directory ? (
                    <FolderIcon className="w-5 h-5 text-blue-500" />
                  ) : (
                    <DocumentIcon className="w-5 h-5 text-gray-400" />
                  )}
                </div>
                <div className="flex-1 min-w-0">
                  <div className={`text-sm font-medium truncate ${
                    file.is_dataset ? 'text-blue-700' : 'text-gray-900'
                  }`}>
                    {file.name}
                    {file.is_dataset && (
                      <span className="ml-2 inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-blue-100 text-blue-800">
                        Dataset
                      </span>
                    )}
                    {!basePath && currentPath === selectedRepo && file.is_directory && !file.is_dataset && (
                      <button
                        onClick={(e) => handleForkBranch(file.name, e)}
                        onMouseEnter={() => setHoveredBranch(file.name)}
                        onMouseLeave={() => setHoveredBranch(null)}
                        className="ml-2 inline-flex items-center gap-1 px-2 py-0.5 rounded text-xs font-medium bg-blue-100 text-blue-800 hover:bg-blue-600 hover:text-white transition-all duration-200 group"
                        title="Click to fork this branch"
                      >
                        {hoveredBranch === file.name ? (
                          <>
                            <Square2StackIcon className="w-3 h-3 animate-pulse" />
                            <span>Fork</span>
                          </>
                        ) : (
                          <>
                            <Square2StackIcon className="w-3 h-3 opacity-60" />
                            <span>Branch</span>
                          </>
                        )}
                      </button>
                    )}
                  </div>
                </div>
                <div className="flex-shrink-0 text-xs text-gray-500">
                  {file.is_file ? formatFileSize(file.size) : '—'}
                </div>
                <div className="flex-shrink-0 text-xs text-gray-500 w-20">
                  {formatDate(file.modified_at)}
                </div>
              </div>
            ))}

            {files.length === 0 && !loading && (
              <div className="p-8 text-center text-gray-500">
                This directory is empty
              </div>
            )}
          </div>
        )}
      </div>

      {/* Branch Create Dialog */}
      <BranchCreateDialog
        isOpen={showBranchDialog}
        onClose={() => setShowBranchDialog(false)}
        sourceBranch={selectedBranchForFork}
        repo={selectedRepo}
        onBranchCreated={handleBranchCreated}
      />

      {/* File Preview Modal */}
      <FilePreviewModal
        isOpen={!!previewFile}
        onClose={() => setPreviewFile(null)}
        file={previewFile}
      />

      {/* Repo Inspection Dialog */}
      {selectedRepo && currentBranch && (
        <RepoInspectionDialog
          isOpen={showRepoInspection}
          onClose={() => setShowRepoInspection(false)}
          repo={selectedRepo}
          branch={currentBranch}
        />
      )}
    </div>
  );
}
