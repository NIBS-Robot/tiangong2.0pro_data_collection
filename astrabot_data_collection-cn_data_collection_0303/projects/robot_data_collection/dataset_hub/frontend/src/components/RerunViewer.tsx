import React, { useEffect, useRef, useState } from 'react';
import { WebViewer } from '@rerun-io/web-viewer';

interface RerunViewerProps {
  rrdUrl: string | null;
  height?: string;
}

const RerunViewer: React.FC<RerunViewerProps> = ({ rrdUrl, height = '600px' }) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<WebViewer | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const initViewer = async () => {
      if (!containerRef.current) return;

      try {
        setLoading(true);
        setError(null);

        // Clean up previous viewer if it exists
        if (viewerRef.current) {
          try {
            viewerRef.current.stop();
          } catch (e) {
            console.warn('Error stopping previous viewer:', e);
          }
        }

        // Create new viewer instance
        const viewer = new WebViewer();
        viewerRef.current = viewer;

        // Start the viewer with the RRD URL, parent element, and options
        await viewer.start(rrdUrl, containerRef.current, {
          width: '100%',
          height: height,
          hide_welcome_screen: true,
        });

        setLoading(false);
      } catch (err) {
        console.error('Error initializing Rerun viewer:', err);
        setError(err instanceof Error ? err.message : 'Failed to load viewer');
        setLoading(false);
      }
    };

    initViewer();

    // Cleanup on unmount
    return () => {
      if (viewerRef.current) {
        try {
          viewerRef.current.stop();
        } catch (e) {
          console.warn('Error stopping viewer on cleanup:', e);
        }
      }
    };
  }, [rrdUrl, height]);

  return (
    <div className="relative w-full" style={{ height }}>
      {loading && (
        <div className="absolute top-1/2 left-1/2 transform -translate-x-1/2 -translate-y-1/2 z-10 text-center">
          <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600 mx-auto"></div>
          <p className="mt-2 text-sm text-gray-600">Loading Rerun viewer...</p>
        </div>
      )}

      {error && (
        <div className="mb-4 p-4 bg-red-50 border border-red-200 rounded-lg">
          <p className="text-red-700">{error}</p>
        </div>
      )}

      <div
        ref={containerRef}
        className="w-full h-full relative bg-white border border-gray-200 rounded-lg"
        style={{
          minHeight: height,
        }}
      />
    </div>
  );
};

export default RerunViewer;
