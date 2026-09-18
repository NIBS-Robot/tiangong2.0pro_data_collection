/**
 * Parquet file downloader with SHA256-based caching
 */

const CACHE_NAME = 'parquet-files-v1';

interface CacheMetadata {
  url: string;
  checksum: string; // Format: "ALGORITHM:hash"
  size: number;
  timestamp: number;
}

/**
 * Get remote file's checksum from backend via HEAD request
 */
async function getRemoteChecksum(url: string): Promise<string | null> {
  try {
    // Use HEAD request to get checksum without downloading the file
    const headUrl = url.replace(/\/stream$/, '/stream');
    const response = await fetch(headUrl, {
      method: 'HEAD',
      cache: 'no-store',
    });

    if (!response.ok) {
      console.warn(`[Cache] Failed to get checksum: HTTP ${response.status}`);
      return null;
    }

    // Check for X-S3-Checksum header
    const checksum = response.headers.get('X-S3-Checksum');
    if (checksum) {
      // Support multiple checksum formats: MD5:..., SHA256:..., etc.
      if (checksum.includes(':')) {
        const [algorithm, hash] = checksum.split(':', 2);
        console.log(`[Cache] Remote ${algorithm} checksum: ${hash.substring(0, 16)}...`);
        return checksum; // Return full format: "MD5:abc123..." or "SHA256:abc123..."
      } else {
        // Legacy format without algorithm prefix
        console.log(`[Cache] Remote checksum (unknown algorithm): ${checksum.substring(0, 16)}...`);
        return `UNKNOWN:${checksum}`;
      }
    }

    console.warn('[Cache] No checksum available from server');
    return null;
  } catch (error) {
    console.error('[Cache] Error fetching remote checksum:', error);
    return null;
  }
}

/**
 * Get cached file metadata from localStorage
 */
function getCacheMetadata(url: string): CacheMetadata | null {
  const key = `parquet-meta:${url}`;
  const data = localStorage.getItem(key);
  if (!data) return null;

  try {
    return JSON.parse(data) as CacheMetadata;
  } catch {
    return null;
  }
}

/**
 * Store cache metadata in localStorage
 */
function setCacheMetadata(url: string, metadata: CacheMetadata): void {
  const key = `parquet-meta:${url}`;
  localStorage.setItem(key, JSON.stringify(metadata));
}

/**
 * Download a parquet file directly from the server
 * @param url - The URL to download from
 * @param onProgress - Optional progress callback (loaded, total)
 * @returns The file data as a Uint8Array
 */
async function downloadParquetFile(
  url: string,
  onProgress?: (loaded: number, total: number) => void
): Promise<Uint8Array> {
  console.log(`[Download] Fetching parquet file: ${url}`);

  // Disable all browser caching (we manage our own cache)
  const response = await fetch(url, {
    cache: 'no-store',
    headers: {
      'Cache-Control': 'no-cache, no-store, must-revalidate',
      'Pragma': 'no-cache',
    }
  });

  if (!response.ok) {
    throw new Error(`Failed to download parquet file: HTTP ${response.status}`);
  }

  const contentLength = parseInt(response.headers.get('content-length') || '0');
  console.log(`[Download] Content-Length: ${contentLength} bytes`);

  // If we can track progress, use a reader
  if (onProgress && contentLength > 0) {
    const reader = response.body?.getReader();
    if (!reader) {
      throw new Error('Response body is not readable');
    }

    const chunks: Uint8Array[] = [];
    let receivedLength = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      chunks.push(value);
      receivedLength += value.length;
      onProgress(receivedLength, contentLength);
    }

    // Combine chunks into a single Uint8Array
    const totalLength = chunks.reduce((acc, chunk) => acc + chunk.length, 0);
    const uint8Array = new Uint8Array(totalLength);
    let offset = 0;
    for (const chunk of chunks) {
      uint8Array.set(chunk, offset);
      offset += chunk.length;
    }

    console.log(`[Download] Downloaded ${uint8Array.length} bytes`);
    return uint8Array;
  } else {
    // No progress tracking, just get the array buffer directly
    const arrayBuffer = await response.arrayBuffer();
    const uint8Array = new Uint8Array(arrayBuffer);

    console.log(`[Download] Downloaded ${uint8Array.length} bytes`);
    return uint8Array;
  }
}

/**
 * Get or download parquet file with SHA256-based caching
 * 1. Check if file exists in cache
 * 2. Compare SHA256 checksum with remote
 * 3. Download if needed or checksum doesn't match
 * 4. Store in cache
 *
 * @param url - The URL to download from
 * @param onProgress - Optional progress callback (loaded, total)
 * @returns The file data as a Uint8Array
 */
export async function getCachedParquetFile(
  url: string,
  onProgress?: (loaded: number, total: number) => void
): Promise<Uint8Array> {
  console.log(`[Cache] Checking cache for: ${url}`);

  // Get remote checksum first
  const remoteChecksum = await getRemoteChecksum(url);

  // Check cache metadata
  const cachedMeta = getCacheMetadata(url);

  // Open cache
  const cache = await caches.open(CACHE_NAME);
  const cachedResponse = await cache.match(url);

  // If we have a cached file and checksums match, use it
  if (cachedResponse && cachedMeta && remoteChecksum) {
    if (cachedMeta.checksum === remoteChecksum) {
      console.log(`[Cache] Cache hit! Checksums match: ${remoteChecksum}`);
      const arrayBuffer = await cachedResponse.arrayBuffer();
      return new Uint8Array(arrayBuffer);
    } else {
      console.log(`[Cache] Cache exists but checksum mismatch`);
      console.log(`[Cache]   Cached:  ${cachedMeta.checksum}`);
      console.log(`[Cache]   Remote:  ${remoteChecksum}`);
    }
  } else if (cachedResponse && cachedMeta && !remoteChecksum) {
    // No remote checksum available, use cached file
    console.log(`[Cache] Using cached file (no remote checksum available)`);
    const arrayBuffer = await cachedResponse.arrayBuffer();
    return new Uint8Array(arrayBuffer);
  } else {
    console.log(`[Cache] Cache miss - downloading fresh copy`);
  }

  // Download fresh file
  const data = await downloadParquetFile(url, onProgress);

  // Use the remote checksum directly without computing locally
  // This is because browsers can't compute MD5, and we trust the server
  const checksumToStore = remoteChecksum || `SIZE:${data.length}`;
  console.log(`[Cache] Storing checksum: ${checksumToStore}`);

  // Store in cache
  const buffer = new Uint8Array(data).buffer as ArrayBuffer;
  const blob = new Blob([buffer], { type: 'application/octet-stream' });
  const response = new Response(blob);
  await cache.put(url, response);

  // Store metadata with remote checksum
  setCacheMetadata(url, {
    url,
    checksum: checksumToStore,
    size: data.length,
    timestamp: Date.now(),
  });

  console.log(`[Cache] Cached file (${data.length} bytes)`);

  return data;
}
