import { useState, useEffect, useCallback, useRef } from 'react';
import { parquetReadObjects, parquetMetadataAsync } from 'hyparquet';

export interface ParquetColumn {
  name: string;
  type: string;
  path: string[];
}

export interface ParquetMetadata {
  columns: ParquetColumn[];
  numRows: number;
  rowGroups: number;
  version: string;
}

export interface ParquetData {
  data: Record<string, unknown>[];
  metadata: ParquetMetadata | null;
  loading: boolean;
  error: string | null;
  progress: number;
}

interface UseParquetDataOptions {
  url?: string;
  urlFetcher?: () => Promise<string>; // Function to fetch/refresh URL
  columns?: string[];
  maxRows?: number;
  chunkSize?: number;
}

export function useParquetData(options: UseParquetDataOptions = {}): ParquetData & {
  loadData: () => Promise<void>;
} {
  const [data, setData] = useState<Record<string, unknown>[]>([]);
  const [metadata, setMetadata] = useState<ParquetMetadata | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState(0);

  // Use ref to store urlFetcher to avoid triggering re-renders when it changes
  const urlFetcherRef = useRef(options.urlFetcher);
  useEffect(() => {
    urlFetcherRef.current = options.urlFetcher;
  }, [options.urlFetcher]);

  const loadData = useCallback(async () => {
    if (!options.url && !urlFetcherRef.current) return;

    setLoading(true);
    setError(null);
    setProgress(0);

    let attempt = 0;
    const maxAttempts = urlFetcherRef.current ? 2 : 1; // Retry once if urlFetcher is available

    while (attempt < maxAttempts) {
      try {
        // Load file buffer with custom fetch to avoid HEAD request issues
        setProgress(10);

        // Get URL - either from urlFetcher or direct URL
        let url = options.url || '';
        if (urlFetcherRef.current) {
          try {
            url = await urlFetcherRef.current();
          } catch (urlErr) {
            console.error('urlFetcher failed:', urlErr);
            throw new Error('Failed to get URL for parquet file');
          }
        }

        if (!url) {
          throw new Error('No URL available for parquet file');
        }

        console.log(`Fetching parquet from URL (attempt ${attempt + 1}/${maxAttempts}):`, url.substring(0, 100));

        // First, get the file size with a GET request instead of HEAD
        let response;
        try {
          response = await fetch(url, {
            method: 'GET',
            mode: 'cors',
            credentials: 'omit',
          });
        } catch (fetchErr) {
          console.error('Fetch failed with error:', fetchErr);
          throw new Error(`Network error while fetching parquet: ${fetchErr instanceof Error ? fetchErr.message : 'Unknown error'}`);
        }
        if (!response.ok) {
          // If URL fetch failed and we have urlFetcher and haven't retried yet
          if (urlFetcherRef.current && attempt < maxAttempts - 1 && (response.status === 403 || response.status === 404)) {
            attempt++;
            console.log(`Presigned URL expired (${response.status}), retrying with fresh URL...`);
            continue;
          }
          throw new Error(`Failed to fetch parquet file: ${response.status} ${response.statusText}`);
        }

        console.log('Parquet fetch successful, loading data...');

        const arrayBuffer = await response.arrayBuffer();
        setProgress(30);

        // Load metadata first
        const meta = await parquetMetadataAsync(arrayBuffer);
        const parquetMetadata: ParquetMetadata = {
          columns: meta.schema?.map(col => ({
            name: col.name || '',
            type: col.type || '',
            path: []
          })) || [],
          numRows: Number(meta.num_rows || 0),
          rowGroups: meta.row_groups?.length || 0,
          version: String(meta.version || '')
        };
        setMetadata(parquetMetadata);

        setProgress(50);

        // Read data - load all rows up to maxRows for time-series plotting
        const maxRowsToLoad = options.maxRows || Math.min(parquetMetadata.numRows, 10000); // Default limit for performance
        const result = await parquetReadObjects({
          file: arrayBuffer,
          columns: options.columns,
          rowStart: 0,
          rowEnd: maxRowsToLoad,
          rowFormat: 'object'
        });

        setProgress(90);
        setData(Array.isArray(result) ? result : []);
        setProgress(100);
        break; // Success - exit loop

      } catch (err) {
        console.error(`Parquet load error (attempt ${attempt + 1}/${maxAttempts}):`, err);

        // Check if we should retry
        const shouldRetry = urlFetcherRef.current &&
                           attempt < maxAttempts - 1 &&
                           err instanceof Error &&
                           (err.message.includes('fetch') ||
                            err.message.includes('Failed to fetch') ||
                            err.message.includes('NetworkError') ||
                            err.message.includes('403') ||
                            err.message.includes('404'));

        if (shouldRetry) {
          attempt++;
          console.log(`Retrying with fresh URL (${attempt}/${maxAttempts})...`);
          await new Promise(resolve => setTimeout(resolve, 500)); // Small delay before retry
          continue;
        }

        // Final error - no more retries
        const errorMsg = err instanceof Error ? err.message : 'Failed to parse parquet file';
        setError(errorMsg);
        console.error('Parquet parsing error (final):', err);
        break;
      } finally {
        // Always set loading to false at the end of the last attempt
        const isLastAttempt = attempt >= maxAttempts - 1;
        if (isLastAttempt) {
          setLoading(false);
        }
      }
    }
  }, [options.url, options.columns, options.maxRows]);

  useEffect(() => {
    // Only load on mount or when url changes
    // urlFetcher changes don't trigger reload to prevent constant refreshing
    if (options.url || urlFetcherRef.current) {
      loadData();
    }
  }, [loadData, options.url]);

  return {
    data,
    metadata,
    loading,
    error,
    progress,
    loadData
  };
}
