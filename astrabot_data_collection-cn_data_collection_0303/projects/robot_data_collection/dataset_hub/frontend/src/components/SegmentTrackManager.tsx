'use client';

import { useState, useEffect, useCallback, useRef } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import SegmentEditor from './SegmentEditor';
import {
  PlusIcon,
  ChevronUpIcon,
  ChevronDownIcon,
  TrashIcon,
  PencilIcon,
  LockClosedIcon,
  LockOpenIcon,
  EyeIcon,
  EyeSlashIcon
} from '@heroicons/react/24/outline';

interface Segment {
  start: number;
  end: number;
  id: string;
}

interface Track {
  category: string;
  segments: Segment[];
  color: string;
  visible: boolean;
  locked: boolean;
  order: number;
}

interface SegmentTrackManagerProps {
  segments: Record<string, Array<[number, number]>> | null | undefined;
  totalFrames: number;
  currentFrame: number;
  isReviewMode: boolean;
  isExpanded: boolean;
  onExpandToggle: () => void;
  onSegmentsChange: (segments: Record<string, Array<[number, number]>>) => void;
  onFrameClick?: (frame: number) => void;
  hideHeader?: boolean;
}

const DEFAULT_TRACK_COLORS = [
  '#22c55e', // green
  '#ef4444', // red
  '#3b82f6', // blue
  '#f59e0b', // amber
  '#8b5cf6', // violet
  '#ec4899', // pink
  '#14b8a6', // teal
  '#f97316', // orange
];

export default function SegmentTrackManager({
  segments,
  totalFrames,
  currentFrame,
  isReviewMode,
  isExpanded,
  onExpandToggle,
  onSegmentsChange,
  onFrameClick,
  hideHeader = false
}: SegmentTrackManagerProps) {
  const [tracks, setTracks] = useState<Track[]>([]);
  const [editingTrackIndex, setEditingTrackIndex] = useState<number | null>(null);
  const [newTrackName, setNewTrackName] = useState('');
  const containerRef = useRef<HTMLDivElement>(null);

  // Initialize tracks from segments prop
  useEffect(() => {
    if (segments) {
      const newTracks: Track[] = Object.entries(segments).map(([category, segmentPairs], index) => ({
        category,
        segments: segmentPairs.map(([start, end], segIndex) => ({
          start,
          end,
          id: `${category}-${segIndex}-${Date.now()}`
        })),
        color: DEFAULT_TRACK_COLORS[index % DEFAULT_TRACK_COLORS.length],
        visible: true,
        locked: false,
        order: index
      }));
      setTracks(newTracks);
    }
  }, [segments]);

  // Convert tracks back to segments format
  const tracksToSegments = useCallback((): Record<string, Array<[number, number]>> => {
    const result: Record<string, Array<[number, number]>> = {};
    tracks.forEach(track => {
      if (track.segments.length > 0) {
        result[track.category] = track.segments.map(seg => [seg.start, seg.end]);
      }
    });
    return result;
  }, [tracks]);

  // Add new track
  const handleAddTrack = useCallback(() => {
    const newCategory = `track_${tracks.length + 1}`;
    const newTrack: Track = {
      category: newCategory,
      segments: [],
      color: DEFAULT_TRACK_COLORS[tracks.length % DEFAULT_TRACK_COLORS.length],
      visible: true,
      locked: false,
      order: tracks.length
    };
    const updatedTracks = [...tracks, newTrack];
    setTracks(updatedTracks);
    setEditingTrackIndex(tracks.length);
    setNewTrackName(newCategory);
  }, [tracks]);

  // Delete track
  const handleDeleteTrack = useCallback((index: number) => {
    const updatedTracks = tracks.filter((_, i) => i !== index);
    setTracks(updatedTracks);
    onSegmentsChange(tracksToSegments());
  }, [tracks, onSegmentsChange, tracksToSegments]);

  // Rename track
  const handleRenameTrack = useCallback((index: number, newName: string) => {
    const updatedTracks = [...tracks];
    updatedTracks[index].category = newName;
    setTracks(updatedTracks);
    setEditingTrackIndex(null);
    onSegmentsChange(tracksToSegments());
  }, [tracks, onSegmentsChange, tracksToSegments]);

  // Toggle track visibility
  const handleToggleVisibility = useCallback((index: number) => {
    const updatedTracks = [...tracks];
    updatedTracks[index].visible = !updatedTracks[index].visible;
    setTracks(updatedTracks);
  }, [tracks]);

  // Toggle track lock
  const handleToggleLock = useCallback((index: number) => {
    const updatedTracks = [...tracks];
    updatedTracks[index].locked = !updatedTracks[index].locked;
    setTracks(updatedTracks);
  }, [tracks]);

  // Handle segment changes for a track
  const handleTrackSegmentsChange = useCallback((trackIndex: number, newSegments: Segment[]) => {
    const updatedTracks = [...tracks];
    updatedTracks[trackIndex].segments = newSegments;
    setTracks(updatedTracks);

    // Convert to API format and notify parent
    const segmentsMap: Record<string, Array<[number, number]>> = {};
    updatedTracks.forEach(track => {
      if (track.segments.length > 0) {
        segmentsMap[track.category] = track.segments
          .sort((a, b) => a.start - b.start)
          .map(seg => [seg.start, seg.end]);
      }
    });
    onSegmentsChange(segmentsMap);
  }, [tracks, onSegmentsChange]);

  // Header with expand/collapse button
  const renderHeader = () => (
    <div className="flex items-center justify-between px-2 py-1 bg-gray-100 border-b border-gray-300">
      <div className="flex items-center gap-2">
        <button
          onClick={onExpandToggle}
          className="p-1 hover:bg-gray-200 rounded transition-colors"
          title={isExpanded ? "Collapse tracks" : "Expand tracks"}
        >
          {isExpanded ? (
            <ChevronUpIcon className="w-4 h-4" />
          ) : (
            <ChevronDownIcon className="w-4 h-4" />
          )}
        </button>
        <span className="text-xs font-medium text-gray-700">
          Segment Tracks ({tracks.length})
        </span>
      </div>
      {isReviewMode && isExpanded && (
        <button
          onClick={handleAddTrack}
          className="flex items-center gap-1 px-2 py-1 text-xs bg-blue-500 text-white rounded hover:bg-blue-600 transition-colors"
        >
          <PlusIcon className="w-3 h-3" />
          Add Track
        </button>
      )}
    </div>
  );

  // Render individual track
  const renderTrack = (track: Track, index: number) => (
    <div key={`${track.category}-${index}`} className="border-b border-gray-200">
      <div className="flex items-center gap-2 px-2 py-1 bg-gray-50">
        {/* Track controls */}
        <div className="flex items-center gap-1 min-w-[120px]">
          {/* Color indicator */}
          <div
            className="w-3 h-3 rounded-full"
            style={{ backgroundColor: track.color }}
          />

          {/* Track name */}
          {editingTrackIndex === index ? (
            <input
              type="text"
              value={newTrackName}
              onChange={(e) => setNewTrackName(e.target.value)}
              onBlur={() => handleRenameTrack(index, newTrackName)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  handleRenameTrack(index, newTrackName);
                }
              }}
              className="px-1 py-0 text-xs border border-gray-300 rounded w-20"
              autoFocus
            />
          ) : (
            <span className="text-xs font-medium text-gray-700 truncate max-w-[80px]">
              {track.category}
            </span>
          )}

          {/* Track action buttons */}
          {isReviewMode && (
            <div className="flex items-center gap-0.5 ml-1">
              <button
                onClick={() => {
                  setEditingTrackIndex(index);
                  setNewTrackName(track.category);
                }}
                className="p-0.5 hover:bg-gray-200 rounded"
                title="Rename track"
              >
                <PencilIcon className="w-3 h-3" />
              </button>
              <button
                onClick={() => handleToggleVisibility(index)}
                className="p-0.5 hover:bg-gray-200 rounded"
                title={track.visible ? "Hide track" : "Show track"}
              >
                {track.visible ? (
                  <EyeIcon className="w-3 h-3" />
                ) : (
                  <EyeSlashIcon className="w-3 h-3" />
                )}
              </button>
              <button
                onClick={() => handleToggleLock(index)}
                className="p-0.5 hover:bg-gray-200 rounded"
                title={track.locked ? "Unlock track" : "Lock track"}
              >
                {track.locked ? (
                  <LockClosedIcon className="w-3 h-3" />
                ) : (
                  <LockOpenIcon className="w-3 h-3" />
                )}
              </button>
              <button
                onClick={() => handleDeleteTrack(index)}
                className="p-0.5 hover:bg-red-100 rounded text-red-600"
                title="Delete track"
              >
                <TrashIcon className="w-3 h-3" />
              </button>
            </div>
          )}
        </div>

        {/* Track timeline with SegmentEditor */}
        <div className="flex-1">
          <SegmentEditor
            trackIndex={index}
            segments={track.segments}
            totalFrames={totalFrames}
            currentFrame={currentFrame}
            color={track.color}
            locked={track.locked || !isReviewMode}
            visible={track.visible}
            onSegmentsChange={(newSegments) => handleTrackSegmentsChange(index, newSegments)}
            onFrameClick={onFrameClick}
          />
        </div>
      </div>
    </div>
  );

  return (
    <div ref={containerRef} className={hideHeader ? "" : "bg-white border border-gray-300 rounded"}>
      {!hideHeader && renderHeader()}

      <AnimatePresence>
        {isExpanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="overflow-hidden"
          >
            {tracks.length === 0 ? (
              <div className="p-4 text-center text-gray-500 text-sm">
                {isReviewMode ? (
                  <>No segment tracks. Click &quot;Add Track&quot; to create one.</>
                ) : (
                  <>No segment tracks defined for this episode.</>
                )}
              </div>
            ) : (
              tracks.sort((a, b) => a.order - b.order).map((track, index) => renderTrack(track, index))
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
