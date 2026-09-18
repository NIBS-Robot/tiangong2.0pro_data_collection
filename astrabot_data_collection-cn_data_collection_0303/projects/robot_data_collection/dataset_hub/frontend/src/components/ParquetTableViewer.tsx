'use client';

import { useState, useEffect, useRef } from 'react';
import { Dialog, DialogPanel, DialogBackdrop } from '@headlessui/react';
import { ArrowTopRightOnSquareIcon, XMarkIcon, FolderIcon, ChevronLeftIcon, ChevronRightIcon, PlayIcon, PencilIcon, DocumentTextIcon, TrashIcon, ArrowUturnLeftIcon, ArrowDownTrayIcon, CloudArrowUpIcon, CheckCircleIcon, XCircleIcon } from '@heroicons/react/24/outline';
import { getDuckDBConnection, registerParquetFile } from '@/utils/duckdb';
import { apiClient } from '@/lib/api';
import type { AsyncDuckDBConnection } from '@duckdb/duckdb-wasm';

interface ParquetTableViewerProps {
  path: string;
  getStreamUrl: (path: string) => string;
  isFullScreen?: boolean;
}

// Types for tracking changes
type ChangeType = 'update' | 'delete';

interface RowChange {
  type: ChangeType;
  rowIndex: number;
  originalData: Record<string, unknown>;
  updatedData?: Record<string, unknown>; // For updates
  changes?: Record<string, { old: unknown; new: unknown }>; // Specific field changes
}

export default function ParquetTableViewer({ path, getStreamUrl, isFullScreen = false }: ParquetTableViewerProps) {
  const [connection, setConnection] = useState<AsyncDuckDBConnection | null>(null);
  const [totalRows, setTotalRows] = useState(0);
  const [columns, setColumns] = useState<string[]>([]);
  const [data, setData] = useState<Record<string, unknown>[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadingProgress, setLoadingProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [enlargedImage, setEnlargedImage] = useState<string | null>(null);
  const [imageGallery, setImageGallery] = useState<{ images: string[]; currentIndex: number } | null>(null);
  const [expandedTextModal, setExpandedTextModal] = useState<{ content: string; isJson: boolean } | null>(null);

  // SQL Query Editor State
  const [sqlQuery, setSqlQuery] = useState('');
  const [queryError, setQueryError] = useState<string | null>(null);
  const [isExecutingQuery, setIsExecutingQuery] = useState(false);
  const [showQueryPanel, setShowQueryPanel] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Edit Mode State
  const [editMode, setEditMode] = useState(false);
  const [changes, setChanges] = useState<Map<number, RowChange>>(new Map());
  const [editingCell, setEditingCell] = useState<{ rowIndex: number; column: string } | null>(null);
  const [editValue, setEditValue] = useState<string>('');
  const [showSQLPanel, setShowSQLPanel] = useState(false);
  const [originalData, setOriginalData] = useState<Record<string, unknown>[]>([]);

  // Cached parquet URL (blob URL from disk cache)
  const [virtualParquetPath, setVirtualParquetPath] = useState<string | null>(null);

  // Download stats
  const [downloadStats, setDownloadStats] = useState<{
    loaded: number;
    total: number;
    phase: 'downloading' | 'registering' | 'loading' | 'processing' | 'complete';
    startTime?: number;
  } | null>(null);

  // Upload state
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<string | null>(null);
  const [uploadPercentage, setUploadPercentage] = useState<number>(0);

  // Toast notification state
  const [toast, setToast] = useState<{
    show: boolean;
    type: 'success' | 'error';
    title: string;
    message: string;
    commitId?: string;
  }>({ show: false, type: 'success', title: '', message: '' });

  // Get the stream URL (synchronous for backend streaming)
  const url = getStreamUrl(path);

  // Helper to deep copy data with BigInt support
  const deepCopyData = (data: Record<string, unknown>[]): Record<string, unknown>[] => {
    return data.map(row => {
      const newRow: Record<string, unknown> = {};
      Object.keys(row).forEach(key => {
        const value = row[key];
        if (typeof value === 'bigint') {
          newRow[key] = value; // Keep BigInt as is
        } else if (value && typeof value === 'object') {
          try {
            newRow[key] = JSON.parse(JSON.stringify(value));
          } catch {
            newRow[key] = value; // Fallback for non-serializable values
          }
        } else {
          newRow[key] = value;
        }
      });
      return newRow;
    });
  };


  // Helper function to detect if a string is base64 encoded image data
  const isBase64Image = (value: unknown): boolean => {
    if (typeof value !== 'string') return false;
    return /^data:image\/[a-zA-Z]+;base64,/.test(value) ||
           (value.length > 100 && /^[A-Za-z0-9+/]+={0,2}$/.test(value.slice(0, 100)));
  };

  // Helper function to detect if value is an array of base64 images
  const isBase64ImageArray = (value: unknown): boolean => {
    if (!Array.isArray(value) || value.length === 0) return false;
    return isBase64Image(value[0]);
  };

  // Helper function to detect if value is JSON object or array
  const isJsonObject = (value: unknown): boolean => {
    if (value === null || typeof value !== 'object') return false;
    // Exclude base64 image arrays
    if (isBase64ImageArray(value)) return false;
    // Include both objects and arrays
    return true;
  };

  // Helper function to add syntax highlighting to JSON
  const syntaxHighlightJson = (json: string): React.ReactNode => {
    try {
      const lines = json.split('\n');
      return lines.map((line, i) => {
        let highlightedLine = line;

        // Highlight property names (keys with colons)
        highlightedLine = highlightedLine.replace(
          /"([^"]+)":/g,
          '<span class="text-blue-600 font-semibold">"$1"</span>:'
        );

        // Highlight string values
        highlightedLine = highlightedLine.replace(
          /:\s*"([^"]*)"/g,
          ': <span class="text-green-600">"$1"</span>'
        );

        // Highlight numbers (both after colon and standalone)
        highlightedLine = highlightedLine.replace(
          /:\s*(-?\d+\.?\d*)\b/g,
          ': <span class="text-purple-600">$1</span>'
        );
        highlightedLine = highlightedLine.replace(
          /([,\[])\s*(-?\d+\.?\d*)\b/g,
          '$1 <span class="text-purple-600">$2</span>'
        );

        // Highlight booleans
        highlightedLine = highlightedLine.replace(
          /:\s*(true|false)\b/g,
          ': <span class="text-orange-600">$1</span>'
        );

        // Highlight null
        highlightedLine = highlightedLine.replace(
          /:\s*(null)\b/g,
          ': <span class="text-gray-400 italic">$1</span>'
        );

        // Highlight brackets and braces
        highlightedLine = highlightedLine.replace(
          /([[\]{}])/g,
          '<span class="text-gray-600 font-bold">$1</span>'
        );

        return (
          <div key={i} dangerouslySetInnerHTML={{ __html: highlightedLine }} />
        );
      });
    } catch {
      return json;
    }
  };

  // Helper function to check if a value is editable (primitive types and JSON objects/arrays, excluding images)
  const isEditableValue = (value: unknown): boolean => {
    if (value === null || value === undefined) return true;

    // Exclude images and image arrays - they cannot be edited
    if (isBase64Image(value) || isBase64ImageArray(value)) return false;

    const type = typeof value;
    // Allow primitives and objects (for JSON editing)
    return type === 'string' || type === 'number' || type === 'boolean' || type === 'bigint' || type === 'object';
  };

  // Helper function to handle cell edit
  const handleCellEdit = (rowIndex: number, column: string, newValue: string) => {
    const row = data[rowIndex];
    const originalRow = originalData[rowIndex];
    const oldValue = row[column];

    // Parse the new value based on the old value's type
    let parsedValue: unknown = newValue;
    if (typeof oldValue === 'number') {
      parsedValue = Number(newValue);
      if (isNaN(parsedValue as number)) {
        alert('Invalid number format');
        return;
      }
    } else if (typeof oldValue === 'bigint') {
      try {
        parsedValue = BigInt(newValue);
      } catch {
        alert('Invalid bigint format');
        return;
      }
    } else if (typeof oldValue === 'boolean') {
      parsedValue = newValue.toLowerCase() === 'true';
    } else if (typeof oldValue === 'object' && oldValue !== null) {
      // Handle JSON objects/arrays - try to parse the edited string as JSON
      try {
        parsedValue = JSON.parse(newValue);
      } catch {
        alert('Invalid JSON format. Please enter valid JSON.');
        return;
      }
    }

    // Update the data
    const newData = [...data];
    newData[rowIndex] = { ...row, [column]: parsedValue };
    setData(newData);

    // Track the change
    const existingChange = changes.get(rowIndex);
    const newChanges = new Map(changes);

    if (existingChange && existingChange.type === 'update') {
      // Merge with existing changes
      existingChange.changes = existingChange.changes || {};
      existingChange.changes[column] = {
        old: originalRow[column],
        new: parsedValue
      };
      existingChange.updatedData = newData[rowIndex];
      newChanges.set(rowIndex, existingChange);
    } else {
      // New change
      newChanges.set(rowIndex, {
        type: 'update',
        rowIndex,
        originalData: originalRow,
        updatedData: newData[rowIndex],
        changes: {
          [column]: {
            old: originalRow[column],
            new: parsedValue
          }
        }
      });
    }

    setChanges(newChanges);
    setEditingCell(null);
  };

  // Helper function to mark row for deletion
  const handleRowDelete = (rowIndex: number) => {
    const newChanges = new Map(changes);
    const originalRow = originalData[rowIndex];

    newChanges.set(rowIndex, {
      type: 'delete',
      rowIndex,
      originalData: originalRow
    });

    setChanges(newChanges);
  };

  // Helper function to undo changes for a specific row
  const handleUndoRow = (rowIndex: number) => {
    const newChanges = new Map(changes);
    newChanges.delete(rowIndex);
    setChanges(newChanges);

    // Restore original data
    const newData = [...data];
    newData[rowIndex] = deepCopyData([originalData[rowIndex]])[0];
    setData(newData);
  };

  // Helper function to generate SQL statements from changes
  const generateSQL = (): string => {
    if (changes.size === 0) return '';

    const statements: string[] = [];
    const tableName = 'dataset'; // Use the alias

    changes.forEach((change) => {
      if (change.type === 'delete') {
        // Generate DELETE statement
        // Need to identify the row - use all columns as WHERE clause
        const whereConditions = columns
          .map(col => {
            const value = change.originalData[col];
            return `${col} = ${SQL.formatValue(value)}`;
          })
          .join(' AND ');

        statements.push(`DELETE FROM ${tableName} WHERE ${whereConditions};`);
      } else if (change.type === 'update' && change.changes && change.updatedData) {
        // Generate UPDATE statement
        const setClause = Object.keys(change.changes)
          .map(col => `${col} = ${SQL.formatValue(change.updatedData![col])}`)
          .join(', ');

        const whereConditions = columns
          .map(col => {
            const value = change.originalData[col];
            return `${col} = ${SQL.formatValue(value)}`;
          })
          .join(' AND ');

        statements.push(`UPDATE ${tableName} SET ${setClause} WHERE ${whereConditions};`);
      }
    });

    return statements.join('\n\n');
  };

  // SQL formatting helper
  const SQL = {
    formatValue: (value: unknown): string => {
      if (value === null || value === undefined) return 'NULL';
      if (typeof value === 'string') return `'${value.replace(/'/g, "''")}'`;
      if (typeof value === 'number') return String(value);
      if (typeof value === 'bigint') return String(value); // Handle BigInt
      if (typeof value === 'boolean') return value ? 'TRUE' : 'FALSE';
      if (typeof value === 'object') {
        try {
          return `'${JSON.stringify(value).replace(/'/g, "''")}'`;
        } catch {
          return `'${String(value).replace(/'/g, "''")}'`; // Fallback for non-serializable objects
        }
      }
      return String(value);
    }
  };

  // Download SQL as file
  const downloadSQL = () => {
    const sql = generateSQL();
    const blob = new Blob([sql], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'parquet_changes.sql';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  // Apply changes and upload modified parquet file (server-side)
  const handleApplyChanges = async () => {
    if (changes.size === 0) {
      alert('No changes to apply');
      return;
    }

    const confirmed = confirm(
      `This will apply ${changes.size} change(s) to the parquet file and upload it, overwriting the original file. Continue?`
    );

    if (!confirmed) return;

    setIsUploading(true);
    setUploadProgress('Generating SQL statements...');
    setUploadPercentage(0);

    try {
      // Generate SQL statements
      const sql = generateSQL();
      const sqlStatements = sql.split(';').map(s => s.trim()).filter(s => s.length > 0);

      setUploadProgress('Sending to server for processing...');
      setUploadPercentage(25);

      // Send SQL statements to backend for server-side editing
      // This avoids memory issues with large files in the browser
      const result = await apiClient.editParquetFile(
        path,
        sqlStatements,
        `Applied ${changes.size} change(s) to parquet file`,
        path.split('/')[1] // Extract branch from path (repo/branch/...)
      );

      setUploadProgress('Server processing complete!');
      setUploadPercentage(100);

      // Show success toast
      setToast({
        show: true,
        type: 'success',
        title: 'Changes Applied Successfully',
        message: `Applied ${changes.size} change(s) and uploaded the modified parquet file.`,
        commitId: result.commit_id
      });

      // Auto-hide toast after 5 seconds
      setTimeout(() => {
        setToast(prev => ({ ...prev, show: false }));
      }, 5000);

      // Reset state
      setChanges(new Map());
      setEditMode(false);
      setShowSQLPanel(false);

      // Optionally reload the data
      // (The user can refresh the page if needed)

    } catch (error) {
      console.error('Error applying changes:', error);
      const errorMessage = error instanceof Error ? error.message : 'Unknown error';

      setToast({
        show: true,
        type: 'error',
        title: 'Failed to Apply Changes',
        message: errorMessage
      });

      // Auto-hide error toast after 8 seconds
      setTimeout(() => {
        setToast(prev => ({ ...prev, show: false }));
      }, 8000);
    } finally {
      setIsUploading(false);
      setUploadProgress(null);
      setUploadPercentage(0);
    }
  };

  // Helper function to format cell value with truncation
  const formatCellValue = (value: unknown, maxLength = 100): { text: string; isTruncated: boolean} => {
    if (value === null || value === undefined) return { text: '', isTruncated: false };

    // Keep JSON compact (no formatting) in cells
    const str = typeof value === 'object' ? JSON.stringify(value) : String(value);

    if (str.length > maxLength) {
      return { text: str.slice(0, maxLength) + '...', isTruncated: true };
    }

    return { text: str, isTruncated: false };
  };

  // Helper function to render cell content (including images and JSON)
  const renderCellContent = (value: unknown, rowIndex?: number, column?: string): React.ReactNode => {
    // Check if row is deleted or changed
    const change = rowIndex !== undefined ? changes.get(rowIndex) : undefined;
    const isDeleted = change?.type === 'delete';
    const isChanged = change?.type === 'update' && column && change.changes?.[column];

    // Handle edit mode for editable cells
    if (editMode && rowIndex !== undefined && column !== undefined && isEditableValue(value)) {
      const isEditing = editingCell?.rowIndex === rowIndex && editingCell?.column === column;

      if (isEditing) {
        return (
          <input
            type="text"
            value={editValue}
            onChange={(e) => setEditValue(e.target.value)}
            onBlur={() => {
              handleCellEdit(rowIndex, column, editValue);
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                handleCellEdit(rowIndex, column, editValue);
              } else if (e.key === 'Escape') {
                setEditingCell(null);
              }
            }}
            autoFocus
            className="w-full px-1 py-0.5 text-xs border border-blue-500 rounded focus:outline-none focus:ring-1 focus:ring-blue-500"
          />
        );
      }

      return (
        <div
          onClick={() => {
            if (!isDeleted) {
              setEditingCell({ rowIndex, column });
              // Stringify objects for editing, keep primitives as-is
              const editableValue = typeof value === 'object' && value !== null
                ? JSON.stringify(value)
                : String(value ?? '');
              setEditValue(editableValue);
            }
          }}
          className={`cursor-text hover:bg-blue-50 px-1 py-0.5 rounded ${
            isChanged ? 'bg-yellow-100 border border-yellow-400' : ''
          } ${isDeleted ? 'line-through text-gray-400' : ''}`}
        >
          {value === null || value === undefined
            ? <span className="text-gray-400">null</span>
            : typeof value === 'object'
              ? JSON.stringify(value)
              : String(value)}
        </div>
      );
    }

    if (value === null || value === undefined) return <span className="text-gray-400">null</span>;

    // Check for array of base64 images and render as folder icon
    if (isBase64ImageArray(value)) {
      const images = (value as unknown[]).map(img => {
        const imgStr = String(img);
        return imgStr.startsWith('data:image/') ? imgStr : `data:image/png;base64,${imgStr}`;
      });

      return (
        <button
          onClick={() => setImageGallery({ images, currentIndex: 0 })}
          className="inline-flex items-center gap-1 px-2 py-1 text-xs text-blue-600 hover:text-blue-800 hover:bg-blue-50 rounded transition-colors"
        >
          <FolderIcon className="w-4 h-4" />
          <span>{images.length} images</span>
        </button>
      );
    }

    // Check for single base64 image and render it
    if (isBase64Image(value)) {
      const imgSrc = typeof value === 'string' && value.startsWith('data:image/')
        ? value
        : `data:image/png;base64,${value}`;

      return (
        <img
          src={imgSrc}
          alt="cell content"
          className="max-w-[200px] max-h-[100px] object-contain cursor-pointer hover:opacity-80 transition-opacity"
          onClick={() => setEnlargedImage(imgSrc)}
        />
      );
    }

    // Check for JSON object and render with expand option
    if (isJsonObject(value)) {
      const { text, isTruncated } = formatCellValue(value, 100);

      return (
        <div className="flex items-start gap-2">
          <span className="text-xs font-mono flex-1">
            {text}
          </span>
          {isTruncated && (
            <button
              onClick={() => setExpandedTextModal({ content: JSON.stringify(value, null, 2), isJson: true })}
              className="flex-shrink-0 p-1 text-blue-600 hover:text-blue-800 hover:bg-blue-50 rounded"
              title="View full JSON"
            >
              <ArrowTopRightOnSquareIcon className="w-4 h-4" />
            </button>
          )}
        </div>
      );
    }

    // Regular text content with expand option
    const { text, isTruncated } = formatCellValue(value, 100);

    if (!isTruncated) {
      return <span className="whitespace-pre-wrap">{text}</span>;
    }

    return (
      <div className="flex items-start gap-2">
        <span className="whitespace-pre-wrap flex-1">{text}</span>
        <button
          onClick={() => setExpandedTextModal({ content: String(value), isJson: false })}
          className="flex-shrink-0 p-1 text-blue-600 hover:text-blue-800 hover:bg-blue-50 rounded"
          title="View full content"
        >
          <ArrowTopRightOnSquareIcon className="w-4 h-4" />
        </button>
      </div>
    );
  };

  // Convert batch data to row objects
  const batchToRowObjects = (batchArray: unknown[]) => {
    return batchArray.map(row => {
      const obj: Record<string, unknown> = {};
      Object.keys(row as Record<string, unknown>).forEach(key => {
        let value = (row as Record<string, unknown>)[key];

        // Handle various array formats from DuckDB
        if (value && typeof value === 'object' && !Array.isArray(value)) {
          const keys = Object.keys(value);
          const hasNumericKeys = keys.length > 0 && keys.every(k => !isNaN(Number(k)));
          const hasLength = 'length' in value;

          if (hasNumericKeys || hasLength) {
            value = Array.from(value as ArrayLike<unknown>);
          }
        }
        // Handle string representations of arrays (fallback)
        else if (typeof value === 'string' && value.startsWith('[') && value.endsWith(']')) {
          try {
            const parsed = JSON.parse(value);
            if (Array.isArray(parsed)) {
              value = parsed;
            }
          } catch {
            // Keep as string if parsing fails
          }
        }

        obj[key] = value;
      });
      return obj;
    });
  };

  // Initialize DuckDB connection and load metadata
  useEffect(() => {
    let cancelled = false;

    async function initialize() {
      try {
        setLoading(true);
        setLoadingProgress(0);
        setError(null);

        // Download and register the parquet file
        console.log('Downloading parquet file...');
        const downloadStartTime = Date.now();
        setDownloadStats({ loaded: 0, total: 0, phase: 'downloading', startTime: downloadStartTime });

        const virtualPath = await registerParquetFile(path, url, (loaded, total) => {
          // Progress: 0% to 15% for download
          const downloadProgress = (loaded / total) * 15;
          setLoadingProgress(downloadProgress);
          setDownloadStats({ loaded, total, phase: 'downloading', startTime: downloadStartTime });
        });

        if (cancelled) return;

        console.log('Parquet file downloaded, registering with DuckDB...');
        setDownloadStats((prev) => prev ? { ...prev, phase: 'registering' } : null);
        setVirtualParquetPath(virtualPath);
        setLoadingProgress(20);

        const conn = await getDuckDBConnection();
        setDownloadStats((prev) => prev ? { ...prev, phase: 'loading' } : null);
        setLoadingProgress(25);

        if (cancelled) return;

        setConnection(conn);

        // Get row count
        const countResult = await conn.query(`
          SELECT COUNT(*) as count FROM read_parquet('${virtualPath}')
        `);
        const count = Number(countResult.toArray()[0].count);
        setDownloadStats((prev) => prev ? { ...prev, phase: 'processing' } : null);
        setLoadingProgress(40);

        if (cancelled) return;

        setTotalRows(count);

        // Set default query (user-facing, without read_parquet wrapper)
        const defaultQuery = `SELECT * FROM dataset LIMIT 50`;
        setSqlQuery(defaultQuery);

        if (cancelled) return;

        // Execute default query with progress tracking
        const executableQuery = defaultQuery.replace(/FROM\s+dataset\b/gi, `FROM read_parquet('${virtualPath}')`);
        const stream = await conn.send(executableQuery);
        const batches: unknown[][] = [];
        let firstBatchRendered = false;
        let totalBatches = 0;

        for await (const batch of stream) {
          if (cancelled) return;

          const batchArray = batch.toArray();
          batches.push(batchArray);
          totalBatches++;

          // Update progress
          const progress = Math.min(40 + (totalBatches * 10), 90);
          setLoadingProgress(progress);

          // Render first batch immediately for quick feedback
          if (!firstBatchRendered && batchArray.length > 0) {
            const allData = batches.flat();
            const rowObjects = batchToRowObjects(allData);

            if (rowObjects.length > 0) {
              setColumns(Object.keys(rowObjects[0]));
              setData(rowObjects);
              setLoading(false);
              firstBatchRendered = true;
            }
          } else if (firstBatchRendered) {
            // Update incrementally as new batches arrive
            const allData = batches.flat();
            const rowObjects = batchToRowObjects(allData);
            setData(rowObjects);
          }
        }

        // Final update with all data
        if (!cancelled) {
          const allData = batches.flat();
          const rowObjects = batchToRowObjects(allData);

          if (rowObjects.length > 0) {
            setColumns(Object.keys(rowObjects[0]));
            setData(rowObjects);
            setOriginalData(deepCopyData(rowObjects)); // Deep copy for tracking
          }
          setDownloadStats((prev) => prev ? { ...prev, phase: 'complete' } : null);
          setLoadingProgress(100);
          setLoading(false);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to initialize DuckDB');
          setLoading(false);
          setLoadingProgress(0);
          setDownloadStats(null);
        }
      }
    }

    initialize();

    return () => {
      cancelled = true;
    };
  }, [path, url]);

  // Execute SQL query
  const executeQuery = async (query: string, conn?: AsyncDuckDBConnection) => {
    const activeConnection = conn || connection;
    if (!activeConnection) {
      setQueryError('Database connection not initialized');
      return;
    }

    if (!virtualParquetPath) {
      setQueryError('Parquet file not yet cached');
      return;
    }

    setIsExecutingQuery(true);
    setQueryError(null);
    setLoading(true);
    setLoadingProgress(0);

    try {
      // Replace 'dataset' alias with cached URL in the query
      const processedQuery = query.replace(/FROM\s+dataset\b/gi, `FROM read_parquet('${virtualParquetPath}')`);

      // Stream results progressively
      const stream = await activeConnection.send(processedQuery);

      const batches: unknown[][] = [];
      let firstBatchRendered = false;
      let totalBatches = 0;

      for await (const batch of stream) {
        const batchArray = batch.toArray();
        batches.push(batchArray);
        totalBatches++;

        // Update progress
        const progress = Math.min(totalBatches * 15, 90);
        setLoadingProgress(progress);

        // Render first batch immediately for quick feedback
        if (!firstBatchRendered && batchArray.length > 0) {
          const allData = batches.flat();
          const rowObjects = batchToRowObjects(allData);

          if (rowObjects.length > 0) {
            setColumns(Object.keys(rowObjects[0]));
            setData(rowObjects);
            setLoading(false);
            firstBatchRendered = true;
          }
        } else if (firstBatchRendered) {
          // Update incrementally as new batches arrive
          const allData = batches.flat();
          const rowObjects = batchToRowObjects(allData);
          setData(rowObjects);
        }
      }

      // Final update with all data
      const allData = batches.flat();
      const rowObjects = batchToRowObjects(allData);

      if (rowObjects.length > 0) {
        setColumns(Object.keys(rowObjects[0]));
        setData(rowObjects);
        setOriginalData(deepCopyData(rowObjects)); // Deep copy for tracking
      } else {
        setColumns([]);
        setData([]);
        setOriginalData([]);
      }

      // Reset changes when new query is executed
      setChanges(new Map());
      setEditMode(false);

      setLoadingProgress(100);
      setLoading(false);
      setIsExecutingQuery(false);
    } catch (err) {
      // Parse error message if it's JSON
      let errorMessage = 'Failed to execute query';
      if (err instanceof Error) {
        try {
          const errorObj = JSON.parse(err.message);
          errorMessage = `${errorObj.exception_type || 'Error'}: ${errorObj.exception_message || err.message}`;
        } catch {
          errorMessage = err.message;
        }
      }
      setQueryError(errorMessage);
      setIsExecutingQuery(false);
      setLoading(false);
      setLoadingProgress(0);
    }
  };

  const handleExecuteQuery = () => {
    executeQuery(sqlQuery);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Execute on Cmd+Enter or Ctrl+Enter
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      e.preventDefault();
      handleExecuteQuery();
    }
  };

  // Render the main table content (reusable in both normal and full-screen views)
  const renderTableContent = () => (
    <>
      {/* SQL Query Panel */}
      {showQueryPanel && (
        <div className="w-80 flex flex-col border-r bg-gray-50">
          <div className="px-3 py-2 border-b bg-white">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-gray-700">SQL Query</h3>
              <button
                onClick={() => setShowQueryPanel(false)}
                className="p-1 text-gray-600 hover:text-gray-800 hover:bg-gray-200 rounded transition-colors"
                title="Collapse panel"
              >
                <ChevronLeftIcon className="w-4 h-4" />
              </button>
            </div>
            <p className="text-xs text-gray-500 mt-1">
              Use <code className="bg-gray-100 px-1 rounded">dataset</code> as table name
            </p>
          </div>

          <div className="flex-1 flex flex-col p-3 gap-2">
            <textarea
              ref={textareaRef}
              value={sqlQuery}
              onChange={(e) => setSqlQuery(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={`SELECT * FROM dataset LIMIT 50`}
              className="flex-1 w-full px-3 py-2 text-xs font-mono border rounded resize-none focus:outline-none focus:ring-2 focus:ring-blue-500"
            />

            <button
              onClick={handleExecuteQuery}
              disabled={isExecutingQuery || !sqlQuery.trim()}
              className={`w-full flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium rounded ${
                isExecutingQuery || !sqlQuery.trim()
                  ? 'bg-gray-200 text-gray-400 cursor-not-allowed'
                  : 'bg-blue-600 text-white hover:bg-blue-700'
              }`}
            >
              <PlayIcon className="w-4 h-4" />
              {isExecutingQuery ? 'Executing...' : 'Execute Query'}
            </button>

            <p className="text-xs text-gray-500">
              Press <kbd className="px-1 py-0.5 bg-gray-200 rounded text-xs">⌘ + Enter</kbd> to execute
            </p>

            {queryError && (
              <div className="p-3 bg-red-50 border border-red-200 rounded text-xs text-red-700 max-h-32 overflow-y-auto break-words">
                <div className="font-semibold mb-1">Query Error:</div>
                <div className="whitespace-pre-wrap">{queryError}</div>
              </div>
            )}
          </div>

          <div className="px-3 py-2 border-t bg-white text-xs text-gray-600">
            <div className="space-y-1">
              <p className="font-semibold">Query Tips:</p>
              <p className="text-gray-500">Use <code className="bg-gray-100 px-1 rounded">dataset</code> as the table name in your queries.</p>
              <p className="font-semibold mt-2">Examples:</p>
              <code className="block bg-gray-100 p-1 rounded mt-1">SELECT * FROM dataset LIMIT 10</code>
              <code className="block bg-gray-100 p-1 rounded mt-1">SELECT col1, col2 FROM dataset WHERE col1 &gt; 100</code>
              <code className="block bg-gray-100 p-1 rounded mt-1">SELECT COUNT(*) FROM dataset</code>
            </div>
          </div>
        </div>
      )}

      {/* Main Table Panel */}
      <div className="flex-1 flex flex-col">
        <div className="flex items-center justify-between border-b px-3 py-2 bg-gray-50 text-xs text-gray-600">
          <div className="flex items-center gap-3 flex-1">
            {!showQueryPanel && (
              <button
                onClick={() => setShowQueryPanel(true)}
                className="inline-flex items-center gap-1 px-2 py-1 text-xs text-gray-700 hover:text-gray-900 hover:bg-gray-200 rounded transition-colors border border-gray-300"
                title="Expand SQL Query panel"
              >
                <ChevronRightIcon className="w-4 h-4" />
                <span>SQL Query</span>
              </button>
            )}
            <span>Total Rows in File: {totalRows.toLocaleString()}</span>
            <span>Showing: {data.length} rows</span>
            {editMode && changes.size > 0 && (
              <span className="px-2 py-1 bg-yellow-100 text-yellow-800 rounded font-semibold">
                {changes.size} change{changes.size !== 1 ? 's' : ''}
              </span>
            )}
          </div>
          <div className="flex items-center gap-2">
            {editMode ? (
              <>
                <button
                  onClick={() => setShowSQLPanel(!showSQLPanel)}
                  disabled={changes.size === 0}
                  className={`inline-flex items-center gap-1 px-3 py-1 rounded ${
                    changes.size === 0
                      ? 'bg-gray-200 text-gray-400 cursor-not-allowed'
                      : 'bg-blue-600 text-white hover:bg-blue-700'
                  }`}
                >
                  <DocumentTextIcon className="w-4 h-4" />
                  {showSQLPanel ? 'Hide' : 'Show'} SQL
                </button>
                <button
                  onClick={handleApplyChanges}
                  disabled={changes.size === 0 || isUploading}
                  className={`inline-flex items-center gap-1 px-3 py-1 rounded ${
                    changes.size === 0 || isUploading
                      ? 'bg-gray-200 text-gray-400 cursor-not-allowed'
                      : 'bg-green-600 text-white hover:bg-green-700'
                  }`}
                >
                  <CloudArrowUpIcon className="w-4 h-4" />
                  Apply Changes
                </button>
                <button
                  onClick={() => {
                    setEditMode(false);
                    setShowSQLPanel(false);
                  }}
                  disabled={isUploading}
                  className="px-3 py-1 bg-gray-600 text-white rounded hover:bg-gray-700 disabled:bg-gray-400 disabled:cursor-not-allowed"
                >
                  Exit Edit Mode
                </button>
              </>
            ) : (
              <>
                <button
                  onClick={() => setEditMode(true)}
                  className="inline-flex items-center gap-1 px-3 py-1 bg-orange-600 text-white rounded hover:bg-orange-700"
                >
                  <PencilIcon className="w-4 h-4" />
                  Edit Mode
                </button>
                <a className="inline-flex items-center gap-1 text-blue-600 hover:text-blue-800"
                   href={url} download>
                  <ArrowDownTrayIcon className="w-4 h-4" /> Download
                </a>
              </>
            )}
          </div>
        </div>

        <div className="flex-1 overflow-auto">
          {loading && downloadStats ? (
            <div className="flex items-center justify-center h-full bg-gradient-to-br from-gray-50 to-gray-100">
              <div className="w-full max-w-2xl mx-auto p-8">
                <div className="bg-white rounded-lg shadow-lg p-8">
                  {/* Header */}
                  <div className="text-center mb-6">
                    <h3 className="text-2xl font-semibold text-gray-800 mb-2">
                      Loading Parquet File
                    </h3>
                    <p className="text-sm text-gray-500">{path.split('/').pop()}</p>
                  </div>

                  {/* Progress Bar */}
                  <div className="mb-6">
                    <div className="flex items-center justify-between mb-2">
                      <span className="text-sm font-medium text-gray-700 capitalize">
                        {downloadStats.phase === 'downloading' && 'Downloading from server'}
                        {downloadStats.phase === 'registering' && 'Registering with DuckDB'}
                        {downloadStats.phase === 'loading' && 'Initializing DuckDB'}
                        {downloadStats.phase === 'processing' && 'Processing parquet data'}
                        {downloadStats.phase === 'complete' && 'Complete'}
                      </span>
                      <span className="text-sm font-mono font-bold text-blue-600">
                        {Math.round(loadingProgress)}%
                      </span>
                    </div>
                    <div className="w-full bg-gray-200 rounded-full h-4 overflow-hidden shadow-inner">
                      <div
                        className="bg-gradient-to-r from-blue-500 to-blue-600 h-4 rounded-full transition-all duration-300 ease-out shadow-sm"
                        style={{ width: `${loadingProgress}%` }}
                      />
                    </div>
                  </div>

                  {/* Stats Grid */}
                  <div className="grid grid-cols-2 gap-4 mb-4">
                    {downloadStats.phase === 'downloading' && downloadStats.total > 0 && (
                      <>
                        <div className="bg-gray-50 rounded-lg p-4 border border-gray-200">
                          <div className="text-xs text-gray-500 mb-1">Downloaded</div>
                          <div className="text-lg font-semibold text-gray-800">
                            {(downloadStats.loaded / 1024 / 1024).toFixed(2)} MB
                          </div>
                        </div>
                        <div className="bg-gray-50 rounded-lg p-4 border border-gray-200">
                          <div className="text-xs text-gray-500 mb-1">Total Size</div>
                          <div className="text-lg font-semibold text-gray-800">
                            {(downloadStats.total / 1024 / 1024).toFixed(2)} MB
                          </div>
                        </div>
                        <div className="bg-gray-50 rounded-lg p-4 border border-gray-200">
                          <div className="text-xs text-gray-500 mb-1">Download Speed</div>
                          <div className="text-lg font-semibold text-gray-800">
                            {downloadStats.loaded > 0 && downloadStats.startTime ?
                              `${((downloadStats.loaded / 1024 / 1024) / ((Date.now() - downloadStats.startTime) / 1000)).toFixed(1)} MB/s`
                              : '—'}
                          </div>
                        </div>
                        <div className="bg-gray-50 rounded-lg p-4 border border-gray-200">
                          <div className="text-xs text-gray-500 mb-1">Remaining</div>
                          <div className="text-lg font-semibold text-gray-800">
                            {((downloadStats.total - downloadStats.loaded) / 1024 / 1024).toFixed(2)} MB
                          </div>
                        </div>
                      </>
                    )}
                    {downloadStats.phase !== 'downloading' && (
                      <>
                        <div className="bg-gray-50 rounded-lg p-4 border border-gray-200">
                          <div className="text-xs text-gray-500 mb-1">File Size</div>
                          <div className="text-lg font-semibold text-gray-800">
                            {downloadStats.total > 0 ? `${(downloadStats.total / 1024 / 1024).toFixed(2)} MB` : '—'}
                          </div>
                        </div>
                        <div className="bg-gray-50 rounded-lg p-4 border border-gray-200">
                          <div className="text-xs text-gray-500 mb-1">Status</div>
                          <div className="text-lg font-semibold text-gray-800 capitalize">
                            {downloadStats.phase}
                          </div>
                        </div>
                        {totalRows > 0 && (
                          <div className="bg-gray-50 rounded-lg p-4 border border-gray-200 col-span-2">
                            <div className="text-xs text-gray-500 mb-1">Total Rows</div>
                            <div className="text-lg font-semibold text-gray-800">
                              {totalRows.toLocaleString()}
                            </div>
                          </div>
                        )}
                      </>
                    )}
                  </div>

                  {/* Loading Spinner */}
                  <div className="flex items-center justify-center pt-4">
                    <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600"></div>
                    <span className="ml-3 text-sm text-gray-600">Please wait...</span>
                  </div>
                </div>
              </div>
            </div>
          ) : loading && loadingProgress === 0 ? (
            <div className="flex items-center justify-center h-full">
              <div className="text-center">
                <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600 mx-auto mb-4"></div>
                <p className="text-gray-500">Initializing...</p>
              </div>
            </div>
          ) : error ? (
            <div className="p-4 text-red-600">Error: {error}</div>
          ) : data && data.length > 0 ? (
            <div className="overflow-auto">
              <table className="min-w-full text-xs border-collapse">
                <thead className="sticky top-0 bg-gray-100 z-10">
                  <tr>
                    <th className="px-2 py-1 text-left font-semibold text-gray-700 border border-gray-300">#</th>
                    {editMode && (
                      <th className="px-2 py-1 text-left font-semibold text-gray-700 border border-gray-300 w-20">Actions</th>
                    )}
                    {columns.map(col => (
                      <th key={col} className="px-2 py-1 text-left font-semibold text-gray-700 border border-gray-300">{col}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {data.map((row: Record<string, unknown>, idx) => {
                    const change = changes.get(idx);
                    const isDeleted = change?.type === 'delete';
                    const hasChanges = changes.has(idx);

                    return (
                      <tr
                        key={idx}
                        className={`
                          ${idx % 2 === 0 ? 'bg-white' : 'bg-gray-50'}
                          ${isDeleted ? 'bg-red-50' : ''}
                          ${hasChanges && !isDeleted ? 'bg-yellow-50' : ''}
                        `}
                      >
                        <td className="px-2 py-1 border border-gray-300 text-gray-500">
                          {idx + 1}
                        </td>
                        {editMode && (
                          <td className="px-2 py-1 border border-gray-300">
                            <div className="flex items-center gap-1">
                              {hasChanges ? (
                                <button
                                  onClick={() => handleUndoRow(idx)}
                                  className="p-1 text-gray-600 hover:text-gray-800 hover:bg-gray-200 rounded"
                                  title="Undo changes"
                                >
                                  <ArrowUturnLeftIcon className="w-3 h-3" />
                                </button>
                              ) : (
                                <button
                                  onClick={() => handleRowDelete(idx)}
                                  className="p-1 text-red-600 hover:text-red-800 hover:bg-red-100 rounded"
                                  title="Mark for deletion"
                                >
                                  <TrashIcon className="w-3 h-3" />
                                </button>
                              )}
                            </div>
                          </td>
                        )}
                        {columns.map(col => (
                          <td key={col} className="px-2 py-1 border border-gray-300 align-top max-w-xs overflow-hidden">
                            <div className="overflow-hidden text-ellipsis">
                              {renderCellContent(row[col], idx, col)}
                            </div>
                          </td>
                        ))}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="p-4 text-gray-500">No data</div>
          )}
        </div>
      </div>

      {/* SQL Export Panel */}
      {showSQLPanel && editMode && (
        <div className="w-[500px] flex flex-col border-l bg-gray-50 max-h-full">
          <div className="px-3 py-2 border-b bg-white flex items-center justify-between flex-shrink-0">
            <h3 className="text-sm font-semibold text-gray-700">Generated SQL</h3>
            <button
              onClick={() => setShowSQLPanel(false)}
              className="text-gray-400 hover:text-gray-600"
            >
              <XMarkIcon className="w-4 h-4" />
            </button>
          </div>

          <div className="flex-1 overflow-auto p-3 min-h-0">
            <pre className="text-xs font-mono whitespace-pre-wrap bg-white p-3 rounded border break-words">
              {generateSQL()}
            </pre>
          </div>

          <div className="p-3 border-t bg-white space-y-2 flex-shrink-0">
            <button
              onClick={downloadSQL}
              disabled={changes.size === 0}
              className={`w-full flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium rounded ${
                changes.size === 0
                  ? 'bg-gray-200 text-gray-400 cursor-not-allowed'
                  : 'bg-green-600 text-white hover:bg-green-700'
              }`}
            >
              <ArrowDownTrayIcon className="w-4 h-4" />
              Download SQL
            </button>

            <div className="text-xs text-gray-600">
              <p className="font-semibold mb-1">Instructions:</p>
              <p className="text-gray-500">
                This SQL will be automatically applied when you click &ldquo;Apply Changes&rdquo;.
              </p>
            </div>
          </div>
        </div>
      )}
    </>
  );

  return (
    <>
      {/* Normal View */}
      <div className={`flex gap-2 ${isFullScreen ? 'h-full' : 'h-[70vh]'}`}>
        {renderTableContent()}
      </div>

      {/* Image Enlargement Modal */}
      <Dialog open={!!enlargedImage} onClose={() => setEnlargedImage(null)} className="relative z-50">
        <DialogBackdrop className="fixed inset-0 bg-black/50 backdrop-blur-sm transition-opacity duration-300 data-[closed]:opacity-0" />

        <div className="fixed inset-0 overflow-y-auto">
          <div className="flex min-h-full items-center justify-center p-4">
            <DialogPanel className="relative max-w-[90vw] max-h-[90vh] transform overflow-hidden rounded-lg bg-white shadow-2xl transition-all duration-300 data-[closed]:scale-95 data-[closed]:opacity-0">
              <button
                onClick={() => setEnlargedImage(null)}
                className="absolute top-2 right-2 z-10 p-2 bg-white rounded-full hover:bg-gray-100 shadow-lg"
              >
                <XMarkIcon className="w-6 h-6 text-gray-700" />
              </button>
              {enlargedImage && (
                <img
                  src={enlargedImage}
                  alt="Enlarged view"
                  className="max-w-[90vw] max-h-[90vh] object-contain"
                />
              )}
            </DialogPanel>
          </div>
        </div>
      </Dialog>

      {/* Image Gallery Modal */}
      <Dialog open={!!imageGallery} onClose={() => setImageGallery(null)} className="relative z-50">
        <DialogBackdrop className="fixed inset-0 bg-black/50 backdrop-blur-sm transition-opacity duration-300 data-[closed]:opacity-0" />

        <div className="fixed inset-0 overflow-y-auto">
          <div className="flex min-h-full items-center justify-center p-4">
            <DialogPanel className="relative max-w-[90vw] max-h-[90vh] transform overflow-hidden rounded-lg bg-white shadow-2xl transition-all duration-300 data-[closed]:scale-95 data-[closed]:opacity-0">
              <button
                onClick={() => setImageGallery(null)}
                className="absolute top-2 right-2 z-10 p-2 bg-white rounded-full hover:bg-gray-100 shadow-lg"
              >
                <XMarkIcon className="w-6 h-6 text-gray-700" />
              </button>

              {imageGallery && (
                <div className="relative">
                  <img
                    src={imageGallery.images[imageGallery.currentIndex]}
                    alt={`Image ${imageGallery.currentIndex + 1}`}
                    className="max-w-[90vw] max-h-[90vh] object-contain"
                  />

                  {imageGallery.images.length > 1 && (
                    <>
                      <button
                        onClick={() => setImageGallery({
                          ...imageGallery,
                          currentIndex: (imageGallery.currentIndex - 1 + imageGallery.images.length) % imageGallery.images.length
                        })}
                        className="absolute left-2 top-1/2 -translate-y-1/2 p-2 bg-white rounded-full hover:bg-gray-100 shadow-lg"
                      >
                        <ChevronLeftIcon className="w-6 h-6 text-gray-700" />
                      </button>
                      <button
                        onClick={() => setImageGallery({
                          ...imageGallery,
                          currentIndex: (imageGallery.currentIndex + 1) % imageGallery.images.length
                        })}
                        className="absolute right-2 top-1/2 -translate-y-1/2 p-2 bg-white rounded-full hover:bg-gray-100 shadow-lg"
                      >
                        <ChevronRightIcon className="w-6 h-6 text-gray-700" />
                      </button>

                      <div className="absolute bottom-2 left-1/2 -translate-x-1/2 px-3 py-1 bg-black/70 text-white text-sm rounded-full">
                        {imageGallery.currentIndex + 1} / {imageGallery.images.length}
                      </div>
                    </>
                  )}
                </div>
              )}
            </DialogPanel>
          </div>
        </div>
      </Dialog>

      {/* Text Content Modal */}
      <Dialog open={!!expandedTextModal} onClose={() => setExpandedTextModal(null)} className="relative z-50">
        <DialogBackdrop className="fixed inset-0 bg-black/50 backdrop-blur-sm transition-opacity duration-300 data-[closed]:opacity-0" />

        <div className="fixed inset-0 overflow-y-auto">
          <div className="flex min-h-full items-center justify-center p-4">
            <DialogPanel className="relative w-full max-w-4xl max-h-[90vh] transform overflow-hidden rounded-lg bg-white shadow-2xl transition-all duration-300 data-[closed]:scale-95 data-[closed]:opacity-0">
              <div className="flex items-center justify-between px-4 py-3 border-b bg-gray-50">
                <h3 className="text-sm font-semibold text-gray-700">
                  {expandedTextModal?.isJson ? 'JSON Content' : 'Full Content'}
                </h3>
                <button
                  onClick={() => setExpandedTextModal(null)}
                  className="p-1 text-gray-400 hover:text-gray-600 hover:bg-gray-200 rounded"
                >
                  <XMarkIcon className="w-5 h-5" />
                </button>
              </div>

              {expandedTextModal && (
                <div className="overflow-y-auto max-h-[calc(90vh-4rem)] p-4">
                  {expandedTextModal.isJson ? (
                    <pre className="text-xs font-mono whitespace-pre bg-gray-50 p-4 rounded border">
                      {syntaxHighlightJson(expandedTextModal.content)}
                    </pre>
                  ) : (
                    <div className="text-sm whitespace-pre-wrap break-words">
                      {expandedTextModal.content}
                    </div>
                  )}
                </div>
              )}
            </DialogPanel>
          </div>
        </div>
      </Dialog>

      {/* Upload Progress Modal */}
      <Dialog open={isUploading} onClose={() => {}} className="relative z-50">
        <DialogBackdrop className="fixed inset-0 bg-black/50 backdrop-blur-sm" />

        <div className="fixed inset-0 overflow-y-auto">
          <div className="flex min-h-full items-center justify-center p-4">
            <DialogPanel className="relative w-full max-w-md transform overflow-hidden rounded-lg bg-white shadow-2xl">
              <div className="p-6">
                {/* Header */}
                <div className="text-center mb-6">
                  <CloudArrowUpIcon className="w-12 h-12 mx-auto mb-3 text-blue-600" />
                  <h3 className="text-lg font-semibold text-gray-800 mb-1">
                    Applying Changes
                  </h3>
                  <p className="text-sm text-gray-500">
                    Please wait while we upload your changes
                  </p>
                </div>

                {/* Current Phase */}
                <div className="mb-4">
                  <p className="text-sm font-medium text-gray-700 mb-2">
                    {uploadProgress || 'Processing...'}
                  </p>
                </div>

                {/* Progress Bar */}
                {uploadPercentage > 0 && (
                  <div className="mb-4">
                    <div className="flex items-center justify-between mb-2">
                      <span className="text-xs text-gray-600">Upload Progress</span>
                      <span className="text-xs font-mono font-bold text-blue-600">
                        {uploadPercentage}%
                      </span>
                    </div>
                    <div className="w-full bg-gray-200 rounded-full h-3 overflow-hidden shadow-inner">
                      <div
                        className="bg-gradient-to-r from-blue-500 to-blue-600 h-3 rounded-full transition-all duration-300 ease-out"
                        style={{ width: `${uploadPercentage}%` }}
                      />
                    </div>
                  </div>
                )}

                {/* Loading Spinner */}
                <div className="flex items-center justify-center pt-4">
                  <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600"></div>
                  <span className="ml-3 text-sm text-gray-600">Please wait...</span>
                </div>
              </div>
            </DialogPanel>
          </div>
        </div>
      </Dialog>

      {/* Toast Notification */}
      {toast.show && (
        <div className="fixed bottom-6 right-6 z-50 animate-in slide-in-from-bottom-5 duration-300">
          <div className={`min-w-[400px] max-w-md rounded-lg shadow-2xl border ${
            toast.type === 'success'
              ? 'bg-white border-green-200'
              : 'bg-white border-red-200'
          }`}>
            <div className="p-4">
              <div className="flex items-start gap-3">
                <div className={`flex-shrink-0 ${
                  toast.type === 'success' ? 'text-green-600' : 'text-red-600'
                }`}>
                  {toast.type === 'success' ? (
                    <CheckCircleIcon className="w-6 h-6" />
                  ) : (
                    <XCircleIcon className="w-6 h-6" />
                  )}
                </div>

                <div className="flex-1 min-w-0">
                  <h3 className={`text-sm font-semibold mb-1 ${
                    toast.type === 'success' ? 'text-green-900' : 'text-red-900'
                  }`}>
                    {toast.title}
                  </h3>
                  <p className="text-sm text-gray-700">
                    {toast.message}
                  </p>
                  {toast.commitId && (
                    <div className="mt-2 p-2 bg-gray-50 rounded border border-gray-200">
                      <p className="text-xs text-gray-600 mb-1 font-medium">Commit ID:</p>
                      <code className="text-xs font-mono text-gray-800 break-all">
                        {toast.commitId}
                      </code>
                    </div>
                  )}
                </div>

                <button
                  onClick={() => setToast(prev => ({ ...prev, show: false }))}
                  className="flex-shrink-0 text-gray-400 hover:text-gray-600 transition-colors"
                >
                  <XMarkIcon className="w-5 h-5" />
                </button>
              </div>
            </div>

            {/* Progress bar for auto-dismiss */}
            <div className="h-1 bg-gray-100 rounded-b-lg overflow-hidden">
              <div
                className={`h-full ${
                  toast.type === 'success' ? 'bg-green-500' : 'bg-red-500'
                } animate-[shrink_${toast.type === 'success' ? '5' : '8'}s_linear]`}
                style={{
                  animation: `shrink ${toast.type === 'success' ? '5' : '8'}s linear`,
                }}
              />
            </div>
          </div>
        </div>
      )}

      <style jsx>{`
        @keyframes shrink {
          from {
            width: 100%;
          }
          to {
            width: 0%;
          }
        }
      `}</style>
    </>
  );
}
