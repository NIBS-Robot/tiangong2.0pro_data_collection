import * as duckdb from '@duckdb/duckdb-wasm';
import { getCachedParquetFile } from './parquetCache';

let dbInstance: duckdb.AsyncDuckDB | null = null;
let dbPromise: Promise<duckdb.AsyncDuckDB> | null = null;

// Track registered files to clean up old registrations
const registeredFiles = new Map<string, string>();
// Track in-flight downloads to prevent duplicate operations
const inFlightDownloads = new Map<string, Promise<string>>();

export async function initializeDuckDB(): Promise<duckdb.AsyncDuckDB> {
  if (dbInstance) {
    return dbInstance;
  }

  if (dbPromise) {
    return dbPromise;
  }

  dbPromise = (async () => {
    try {
      const JSDELIVR_BUNDLES = duckdb.getJsDelivrBundles();
      const bundle = await duckdb.selectBundle(JSDELIVR_BUNDLES);

      const worker_url = URL.createObjectURL(
        new Blob([`importScripts("${bundle.mainWorker}");`], { type: 'text/javascript' })
      );

      const worker = new Worker(worker_url);
      const logger = new duckdb.ConsoleLogger();
      const db = new duckdb.AsyncDuckDB(logger, worker);

      await db.instantiate(bundle.mainModule, bundle.pthreadWorker);

      dbInstance = db;
      return db;
    } catch (error) {
      dbPromise = null;
      throw error;
    }
  })();

  return dbPromise;
}

export async function getDuckDBConnection(): Promise<duckdb.AsyncDuckDBConnection> {
  const db = await initializeDuckDB();
  return await db.connect();
}

export function resetDuckDB(): void {
  dbInstance = null;
  dbPromise = null;
}

/**
 * Get or download a parquet file with caching and register it with DuckDB
 * Uses SHA256-based cache validation
 * @param path - The file path (used for logging)
 * @param url - The remote URL to download from
 * @param onProgress - Optional progress callback (loaded, total)
 * @returns A virtual file path that can be used with DuckDB's read_parquet()
 */
export async function registerParquetFile(
  path: string,
  url: string,
  onProgress?: (loaded: number, total: number) => void
): Promise<string> {
  // Check if download is already in progress for this URL
  const existingDownload = inFlightDownloads.get(url);
  if (existingDownload) {
    console.log(`[DuckDB] Download already in progress for: ${path}, waiting...`);
    return existingDownload;
  }

  // Start the download and registration process
  const downloadPromise = (async () => {
    try {
      // Get file from cache or download (with SHA256 verification)
      console.log(`[DuckDB] Loading: ${path}`);
      const uint8Array = await getCachedParquetFile(url, onProgress);

      // Initialize DuckDB
      const db = await initializeDuckDB();

      // Drop old registration if it exists
      const existingFileName = registeredFiles.get(url);
      if (existingFileName) {
        try {
          console.log(`[DuckDB] Dropping old file: ${existingFileName}`);
          await db.dropFile(existingFileName);
        } catch (e) {
          console.warn(`[DuckDB] Failed to drop old file:`, e);
        }
      }

      // Create a unique file name using timestamp to force fresh registration
      const fileName = `parquet_${Date.now()}_${Math.random().toString(36).substring(7)}.parquet`;

      // Register the file with DuckDB's virtual file system
      await db.registerFileBuffer(fileName, uint8Array);

      console.log(`[DuckDB] Registered: ${fileName} (${uint8Array.length} bytes)`);

      // Store the mapping
      registeredFiles.set(url, fileName);

      return fileName;
    } finally {
      // Clean up in-flight tracking
      inFlightDownloads.delete(url);
    }
  })();

  inFlightDownloads.set(url, downloadPromise);
  return downloadPromise;
}

/**
 * Apply SQL changes to a parquet file and export the result
 * @param virtualPath - The virtual file path in DuckDB (from getCachedParquetUrl)
 * @param sqlStatements - Array of SQL statements to execute (UPDATE, DELETE, etc.)
 * @returns Uint8Array of the modified parquet file
 */
export async function applyChangesAndExport(
  virtualPath: string,
  sqlStatements: string[]
): Promise<Uint8Array> {
  const conn = await getDuckDBConnection();

  try {
    // Create a temporary table with the original data
    await conn.query(`
      CREATE TEMP TABLE temp_modified AS
      SELECT * FROM read_parquet('${virtualPath}')
    `);

    // Execute all SQL statements on the temp table
    for (const sql of sqlStatements) {
      // Replace references to 'dataset' with 'temp_modified'
      const modifiedSql = sql.replace(/FROM\s+dataset\b/gi, 'FROM temp_modified')
                             .replace(/UPDATE\s+dataset\b/gi, 'UPDATE temp_modified')
                             .replace(/DELETE\s+FROM\s+dataset\b/gi, 'DELETE FROM temp_modified');

      console.log('[DuckDB] Executing SQL:', modifiedSql);
      await conn.query(modifiedSql);
    }

    // Export the modified table to parquet format
    const exportPath = `modified_export_${Date.now()}.parquet`;
    await conn.query(`
      COPY temp_modified TO '${exportPath}' (FORMAT PARQUET)
    `);

    // Read the exported file from DuckDB's virtual filesystem
    const db = await initializeDuckDB();
    const buffer = await db.copyFileToBuffer(exportPath);

    // Clean up the temporary export file
    try {
      await db.dropFile(exportPath);
    } catch (e) {
      console.warn('[DuckDB] Failed to clean up temporary export file:', e);
    }

    // Drop the temporary table
    await conn.query('DROP TABLE IF EXISTS temp_modified');

    return buffer;
  } catch (error) {
    // Clean up on error
    try {
      await conn.query('DROP TABLE IF EXISTS temp_modified');
    } catch {
      // Ignore cleanup errors
    }
    throw error;
  }
}
