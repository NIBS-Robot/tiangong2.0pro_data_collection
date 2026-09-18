'use client';

import { Fragment, useEffect, useMemo, useState } from 'react';
import { Dialog, Transition } from '@headlessui/react';
import { XMarkIcon, ArrowTopRightOnSquareIcon, DocumentArrowDownIcon, ArrowsPointingOutIcon, ArrowsPointingInIcon } from '@heroicons/react/24/outline';
import { FileObject } from '@/types/api';
import { apiClient } from '@/lib/api';
import { Highlight, themes } from 'prism-react-renderer';
import type { PrismTheme, Language } from 'prism-react-renderer';
import ParquetTableViewer from './ParquetTableViewer';

interface FilePreviewModalProps {
  isOpen: boolean;
  onClose: () => void;
  file: FileObject | null;
}

const TEXT_EXTS = [
  'txt','md','json','jsonl','yml','yaml','csv','log','xml','html','css','scss','toml','ini','cfg','conf',
  'ts','tsx','js','jsx','py','sh','rs','go'
];
const VIDEO_EXTS = ['mp4','webm','mov','avi','mkv'];

function getExt(path: string): string {
  const i = path.lastIndexOf('.');
  return i >= 0 ? path.slice(i + 1).toLowerCase() : '';
}

function detectType(path: string): 'text' | 'video' | 'parquet' | 'other' {
  const ext = getExt(path);
  if (ext === 'parquet') return 'parquet';
  if (VIDEO_EXTS.includes(ext)) return 'video';
  if (TEXT_EXTS.includes(ext)) return 'text';
  return 'other';
}

function TextViewer({ path }: { path: string }) {
  const [text, setText] = useState<string>('');
  const [fileUrl, setFileUrl] = useState<string>('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [truncated, setTruncated] = useState(false);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      setLoading(true);
      setError(null);
      setTruncated(false);
      try {
        const url = await apiClient.getFileStreamUrl(path);
        if (!cancelled) {
          setFileUrl(url);
        }
        // Try partial fetch (1MB)
        const max = 1024 * 1024;
        const res = await fetch(url, { headers: { Range: `bytes=0-${max - 1}` } });
        if (!res.ok && res.status !== 206) {
          // Fallback to full fetch
          const full = await fetch(url);
          if (!full.ok) throw new Error(`HTTP ${full.status}`);
          const t = await full.text();
          if (!cancelled) setText(t);
        } else {
          const t = await res.text();
          if (!cancelled) {
            setText(t);
            // If we received partial content, mark truncated
            setTruncated(res.status === 206);
          }
        }
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : 'Failed to load file');
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    load();
    return () => { cancelled = true; };
  }, [path]);

  const ext = getExt(path);
  const lang: Language = useMemo(() => {
    if (['ts', 'tsx'].includes(ext)) return 'tsx';
    if (['js', 'jsx'].includes(ext)) return 'jsx';
    if (['json', 'jsonl'].includes(ext)) return 'json';
    if (['yml', 'yaml'].includes(ext)) return 'yaml';
    if (['sh'].includes(ext)) return 'bash';
    if (['py'].includes(ext)) return 'python';
    if (['rs'].includes(ext)) return 'rust';
    if (['go'].includes(ext)) return 'go';
    if (['css'].includes(ext)) return 'css';
    if (['html', 'xml'].includes(ext)) return 'markup';
    if (['md'].includes(ext)) return 'markdown';
    if (['toml'].includes(ext)) return 'toml';
    if (['ini'].includes(ext)) return 'ini';
    // Fallback to markup for unknown/plain text formats
    return 'markup';
  }, [ext]);

  return (
    <div className="flex flex-col h-[70vh]">
      <div className="flex items-center justify-between border-b px-3 py-2 bg-gray-50 text-xs text-gray-600">
        <div className="flex items-center gap-3">
          <span>{lang.toUpperCase()} file</span>
          {truncated && <span className="text-amber-700">Showing first 1MB</span>}
        </div>
        <div className="flex items-center gap-3">
          {fileUrl && (
            <>
              <a className="inline-flex items-center gap-1 text-blue-600 hover:text-blue-800"
                 href={fileUrl} target="_blank" rel="noreferrer">
                <ArrowTopRightOnSquareIcon className="w-4 h-4" /> Open
              </a>
              <a className="inline-flex items-center gap-1 text-blue-600 hover:text-blue-800"
                 href={fileUrl} download>
                <DocumentArrowDownIcon className="w-4 h-4" /> Download
              </a>
            </>
          )}
        </div>
      </div>
      <div className="flex-1 overflow-auto">
        {loading ? (
          <div className="p-4 text-gray-500">Loading...</div>
        ) : error ? (
          <div className="p-4 text-red-600">Error: {error}</div>
        ) : (
          <div className="text-sm">
            <Highlight theme={themes.github as PrismTheme} code={text} language={lang}>
              {({ className, style, tokens, getLineProps, getTokenProps }) => (
                <pre className={className + ' p-3 overflow-auto'} style={style}>
                  {tokens.map((line, i) => (
                    <div key={i} {...getLineProps({ line })}>
                      {line.map((token, key) => (
                        <span key={key} {...getTokenProps({ token })} />
                      ))}
                    </div>
                  ))}
                </pre>
              )}
            </Highlight>
          </div>
        )}
      </div>
    </div>
  );
}

function VideoViewer({ path }: { path: string }) {
  const [videoUrl, setVideoUrl] = useState<string>('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function fetchUrl() {
      setLoading(true);
      setError(null);
      try {
        // Fetch presigned URL for direct S3 access (better performance)
        const url = await apiClient.getFileStreamUrl(path);
        if (!cancelled) {
          setVideoUrl(url);
        }
      } catch (e) {
        if (!cancelled) {
          console.error('Failed to fetch presigned URL, falling back to direct stream:', e);
          // Fallback to direct backend streaming
          setVideoUrl(apiClient.getDirectStreamUrl(path));
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }
    fetchUrl();
    return () => { cancelled = true; };
  }, [path]);

  if (loading) {
    return (
      <div className="w-full bg-black flex items-center justify-center" style={{ height: '80vh' }}>
        <div className="text-white">Loading video...</div>
      </div>
    );
  }

  if (error || !videoUrl) {
    return (
      <div className="w-full bg-black flex items-center justify-center" style={{ height: '80vh' }}>
        <div className="text-red-500">Failed to load video</div>
      </div>
    );
  }

  return (
    <div className="w-full bg-black" style={{ height: '80vh' }}>
      <div className="h-full w-full flex items-center justify-center">
        <video
          src={videoUrl}
          controls
          controlsList="nodownload"
          className="h-full w-auto max-w-full object-contain"
          preload="metadata"
        />
      </div>
    </div>
  );
}

function OtherViewer({ path }: { path: string }) {
  const [fileUrl, setFileUrl] = useState<string>('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    async function fetchUrl() {
      setLoading(true);
      try {
        const url = await apiClient.getFileStreamUrl(path);
        if (!cancelled) {
          setFileUrl(url);
        }
      } catch (e) {
        if (!cancelled) {
          console.error('Failed to fetch presigned URL:', e);
          setFileUrl(apiClient.getDirectStreamUrl(path));
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }
    fetchUrl();
    return () => { cancelled = true; };
  }, [path]);

  return (
    <div className="p-6">
      <div className="text-sm text-gray-700">No inline preview for this file type.</div>
      <div className="mt-3">
        {loading ? (
          <span className="text-gray-500 text-sm">Loading...</span>
        ) : fileUrl ? (
          <a className="inline-flex items-center gap-1 text-blue-600 hover:text-blue-800"
             href={fileUrl} target="_blank" rel="noreferrer">
            <ArrowTopRightOnSquareIcon className="w-4 h-4" /> Open in new tab
          </a>
        ) : null}
      </div>
    </div>
  );
}

function ParquetViewer({ path, isFullScreen }: { path: string; isFullScreen?: boolean }) {
  // Use backend streaming for parquet files
  return <ParquetTableViewer path={path} getStreamUrl={(p) => apiClient.getParquetStreamUrl(p)} isFullScreen={isFullScreen} />;
}

export default function FilePreviewModal({ isOpen, onClose, file }: FilePreviewModalProps) {
  const type = useMemo(() => (file ? detectType(file.path) : 'other'), [file]);
  const [isParquetFullScreen, setIsParquetFullScreen] = useState(false);

  return (
    <Transition appear show={isOpen} as={Fragment}>
      <Dialog as="div" className="relative z-50" onClose={onClose}>
        <Transition.Child
          as={Fragment}
          enter="ease-out duration-200" enterFrom="opacity-0" enterTo="opacity-100"
          leave="ease-in duration-150" leaveFrom="opacity-100" leaveTo="opacity-0"
        >
          <div className="fixed inset-0 bg-black/30" />
        </Transition.Child>

        <div className="fixed inset-0 overflow-y-auto">
          <div className="flex min-h-full items-center justify-center p-4 text-center">
            <Transition.Child
              as={Fragment}
              enter="ease-out duration-200" enterFrom="opacity-0 scale-95" enterTo="opacity-100 scale-100"
              leave="ease-in duration-150" leaveFrom="opacity-100 scale-100" leaveTo="opacity-0 scale-95"
            >
              <Dialog.Panel
                className={`transform overflow-hidden rounded-lg text-left align-middle shadow-xl transition-all ${
                  isParquetFullScreen && type === 'parquet'
                    ? 'fixed inset-4 w-auto max-w-none flex flex-col'
                    : 'w-full max-w-6xl'
                }`}
                style={{ backgroundColor: type === 'video' ? '#000' : '#fff' }}
              >
                <div className="flex items-center justify-between px-4 py-3 border-b" style={{ borderColor: type === 'video' ? '#111' : '#e5e7eb' }}>
                  <Dialog.Title className="text-sm font-semibold text-gray-900 truncate pr-4">
                    {file?.name}
                  </Dialog.Title>
                  <div className="flex items-center gap-2">
                    {type === 'parquet' && (
                      <button
                        onClick={() => setIsParquetFullScreen(!isParquetFullScreen)}
                        className="p-2 rounded hover:bg-gray-100"
                        title={isParquetFullScreen ? "Exit full screen" : "Expand to full screen"}
                      >
                        {isParquetFullScreen ? (
                          <ArrowsPointingInIcon className="w-5 h-5 text-gray-600" />
                        ) : (
                          <ArrowsPointingOutIcon className="w-5 h-5 text-gray-600" />
                        )}
                      </button>
                    )}
                    <button onClick={onClose} className="p-2 rounded hover:bg-gray-100">
                      <XMarkIcon className="w-5 h-5 text-gray-600" />
                    </button>
                  </div>
                </div>

                <div className={isParquetFullScreen && type === 'parquet' ? 'flex-1 overflow-hidden' : ''}>
                  {file && type === 'text' && <TextViewer path={file.path} />}
                  {file && type === 'video' && <VideoViewer path={file.path} />}
                  {file && type === 'parquet' && <ParquetViewer path={file.path} isFullScreen={isParquetFullScreen} />}
                  {file && type === 'other' && <OtherViewer path={file.path} />}
                </div>
              </Dialog.Panel>
            </Transition.Child>
          </div>
        </div>
      </Dialog>
    </Transition>
  );
}
