'use client';

import { useState, useRef, useCallback, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import SegmentEditor from './SegmentEditor';
import { FrameLabel, EpisodeQuality } from '@/types/api';
import {
  TrashIcon,
  PencilIcon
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

interface IntegratedTimelineProps {
  // Frame control
  currentFrame: number;  // Always relative frame (0 to effectiveFrameCount-1)
  totalFrames: number;
  effectiveStartFrame: number;
  effectiveEndFrame: number;
  effectiveFrameCount: number;
  onFrameChange: (frame: number) => void;  // Expects relative frame

  // Review mode
  isReviewMode: boolean;

  // Range editing (for trimming)
  startFrame: number;
  endFrame: number;
  onRangeChange: (start: number, end: number) => void;

  // Skill visualization
  frameLabels?: FrameLabel | null;
  onSkillQualityChange?: (skillIndex: number, quality: EpisodeQuality) => void;
  modifiedSkillQualities?: Record<number, EpisodeQuality>;

  // Segments
  segments?: Record<string, Array<[number, number]>> | null;
  onSegmentsChange: (segments: Record<string, Array<[number, number]>>) => void;

  // UI state
  isExpanded: boolean;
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

// Color palette for skills
const getSkillColor = (skillIndex: number, quality: string): { bg: string; border: string } => {
  const qualityColors = {
    smooth: { bg: 'bg-green-500', border: 'border-green-700' },
    corrected: { bg: 'bg-amber-500', border: 'border-amber-700' },
    fail: { bg: 'bg-red-500', border: 'border-red-700' },
    abort: { bg: 'bg-purple-500', border: 'border-purple-700' },
    'N/A': { bg: 'bg-gray-400', border: 'border-gray-600' }
  };
  return qualityColors[quality as keyof typeof qualityColors] || qualityColors['N/A'];
};

export default function IntegratedTimeline({
  currentFrame,
  totalFrames,
  effectiveStartFrame,
  effectiveEndFrame: _effectiveEndFrame,
  effectiveFrameCount,
  onFrameChange,
  isReviewMode,
  startFrame,
  endFrame,
  onRangeChange,
  frameLabels,
  onSkillQualityChange,
  modifiedSkillQualities = {},
  segments,
  onSegmentsChange,
  isExpanded
}: IntegratedTimelineProps) {
  const timelineRef = useRef<HTMLDivElement>(null);
  const [isDraggingPlayhead, setIsDraggingPlayhead] = useState(false);
  const [isDraggingStart, setIsDraggingStart] = useState(false);
  const [isDraggingEnd, setIsDraggingEnd] = useState(false);
  const [tracks, setTracks] = useState<Track[]>([]);
  const [editingTrackIndex, setEditingTrackIndex] = useState<number | null>(null);
  const [newTrackName, setNewTrackName] = useState('');
  const [contextMenu, setContextMenu] = useState<{ x: number; y: number; skillIndex: number } | null>(null);
  const [dragPreviewFrame, setDragPreviewFrame] = useState<number | null>(null);
  const pendingFrameRef = useRef<number | null>(null);
  const [isHoveringPlayhead, setIsHoveringPlayhead] = useState(false);

  // Close context menu when clicking outside
  useEffect(() => {
    const handleClickOutside = () => setContextMenu(null);
    if (contextMenu) {
      document.addEventListener('click', handleClickOutside);
      return () => document.removeEventListener('click', handleClickOutside);
    }
  }, [contextMenu]);

  // Initialize tracks from segments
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

  // Get position from frame
  const getPositionFromFrame = useCallback((frame: number): number => {
    return (frame / (totalFrames - 1)) * 100;
  }, [totalFrames]);

  // Get frame from mouse position (accounting for label column)
  // Returns relative frame for non-review mode, absolute for review mode
  const getFrameFromPosition = useCallback((clientX: number): number => {
    if (!timelineRef.current) return 0;
    const rect = timelineRef.current.getBoundingClientRect();
    const labelWidth = 128; // 8rem = 128px
    const x = clientX - rect.left - labelWidth;
    const timelineWidth = rect.width - labelWidth;
    const percentage = Math.max(0, Math.min(1, x / timelineWidth));

    if (isReviewMode) {
      // In review mode, return absolute frame
      const absoluteFrame = Math.floor(percentage * (totalFrames - 1));
      return absoluteFrame;
    } else {
      // In normal mode, return relative frame within effective range
      const absoluteFrame = Math.floor(percentage * (totalFrames - 1));
      const relativeFrame = absoluteFrame - effectiveStartFrame;
      return Math.max(0, Math.min(relativeFrame, effectiveFrameCount - 1));
    }
  }, [totalFrames, isReviewMode, effectiveStartFrame, effectiveFrameCount]);

  // Handle timeline click
  const handleTimelineClick = useCallback((e: React.MouseEvent) => {
    if (isDraggingStart || isDraggingEnd || isDraggingPlayhead) return;

    // Check if click is in the timeline area (not label column)
    const target = e.target as HTMLElement;
    if (target.closest('.timeline-area')) {
      const frame = getFrameFromPosition(e.clientX);
      onFrameChange(frame);
    }
  }, [isDraggingStart, isDraggingEnd, isDraggingPlayhead, getFrameFromPosition, onFrameChange]);

  // Handle playhead drag
  const handlePlayheadMouseDown = useCallback((e: React.MouseEvent) => {
    setIsDraggingPlayhead(true);
    e.preventDefault();
    e.stopPropagation();
  }, []);

  // Handle trim handles
  const handleStartMouseDown = useCallback((e: React.MouseEvent) => {
    if (!isReviewMode) return;
    setIsDraggingStart(true);
    e.preventDefault();
    e.stopPropagation();
  }, [isReviewMode]);

  const handleEndMouseDown = useCallback((e: React.MouseEvent) => {
    if (!isReviewMode) return;
    setIsDraggingEnd(true);
    e.preventDefault();
    e.stopPropagation();
  }, [isReviewMode]);

  // Global mouse handlers for dragging
  useEffect(() => {
    const handleMouseMove = (e: MouseEvent) => {
      if (isDraggingPlayhead) {
        const frame = getFrameFromPosition(e.clientX);
        setDragPreviewFrame(frame);
        pendingFrameRef.current = frame;
      } else if (isDraggingStart) {
        // For trim handles, we always work with absolute frames
        if (!timelineRef.current) return;
        const rect = timelineRef.current.getBoundingClientRect();
        const labelWidth = 128;
        const x = e.clientX - rect.left - labelWidth;
        const timelineWidth = rect.width - labelWidth;
        const percentage = Math.max(0, Math.min(1, x / timelineWidth));
        const frame = Math.floor(percentage * (totalFrames - 1));
        const newStart = Math.max(0, Math.min(frame, endFrame - 1));
        onRangeChange(newStart, endFrame);
      } else if (isDraggingEnd) {
        // For trim handles, we always work with absolute frames
        if (!timelineRef.current) return;
        const rect = timelineRef.current.getBoundingClientRect();
        const labelWidth = 128;
        const x = e.clientX - rect.left - labelWidth;
        const timelineWidth = rect.width - labelWidth;
        const percentage = Math.max(0, Math.min(1, x / timelineWidth));
        const frame = Math.floor(percentage * (totalFrames - 1));
        const newEnd = Math.min(totalFrames - 1, Math.max(frame, startFrame + 1));
        onRangeChange(startFrame, newEnd);
      }
    };

    const handleMouseUp = () => {
      if (isDraggingPlayhead && pendingFrameRef.current !== null) {
        // Apply the final frame change when drag ends
        onFrameChange(pendingFrameRef.current);
        pendingFrameRef.current = null;
      }
      setIsDraggingPlayhead(false);
      setIsDraggingStart(false);
      setIsDraggingEnd(false);
      setDragPreviewFrame(null);
    };

    if (isDraggingPlayhead || isDraggingStart || isDraggingEnd) {
      document.addEventListener('mousemove', handleMouseMove);
      document.addEventListener('mouseup', handleMouseUp);
      return () => {
        document.removeEventListener('mousemove', handleMouseMove);
        document.removeEventListener('mouseup', handleMouseUp);
      };
    }
  }, [isDraggingPlayhead, isDraggingStart, isDraggingEnd, startFrame, endFrame, totalFrames, getFrameFromPosition, onFrameChange, onRangeChange, timelineRef]);

  // Track management functions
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
    setTracks([...tracks, newTrack]);
    setEditingTrackIndex(tracks.length);
    setNewTrackName(newCategory);
  }, [tracks]);

  const handleDeleteTrack = useCallback((index: number) => {
    const updatedTracks = tracks.filter((_, i) => i !== index);
    setTracks(updatedTracks);

    // Update segments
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

  const handleTrackSegmentsChange = useCallback((trackIndex: number, newSegments: Segment[]) => {
    const updatedTracks = [...tracks];
    updatedTracks[trackIndex].segments = newSegments;
    setTracks(updatedTracks);

    // Update segments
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

  // Calculate skill segments
  const skillSegments = frameLabels?.skill ? (() => {
    const { skill_sequence, skill_quality, breakpoints } = frameLabels.skill;
    const segments = [];
    let startFrame = 0;

    for (let i = 0; i < skill_sequence.length; i++) {
      const endFrame = i < breakpoints.length ? breakpoints[i] : totalFrames - 1;
      const quality = modifiedSkillQualities[i] || skill_quality[i] || 'N/A';

      segments.push({
        skillName: skill_sequence[i],
        displayName: skill_sequence[i].split('.').pop()?.split('_').slice(0, -1).join('_') || skill_sequence[i],
        quality,
        startFrame,
        endFrame,
        startPercent: getPositionFromFrame(startFrame),
        widthPercent: getPositionFromFrame(endFrame) - getPositionFromFrame(startFrame),
        index: i
      });

      startFrame = endFrame;
    }
    return segments;
  })() : [];

  return (
    <div ref={timelineRef} className="relative overflow-hidden">
      {/* Timeline Grid Layout */}
      <div className="flex">
        {/* Label Column - Fixed Width */}
        <div className="w-32 flex-shrink-0">
          {/* Main track label */}
          <div className="h-12 flex items-center px-2 bg-gray-100 border-y border-r border-gray-200">
            <span className="text-xs font-medium text-gray-700">Skills</span>
          </div>
        </div>

        {/* Timeline Column - Flexible Width */}
        <div className="flex-1 relative">
          {/* Main timeline track with skills */}
          <div className="timeline-area relative h-12 bg-gray-50 border-y border-gray-200" onClick={handleTimelineClick}>
        {/* Skill segments */}
        {skillSegments.map((seg, idx) => {
          const colors = getSkillColor(seg.index, seg.quality);
          return (
            <div
              key={idx}
              className={`absolute top-2 h-8 ${colors.bg} ${colors.border} border opacity-80 transition-opacity hover:opacity-100 ${isReviewMode ? 'cursor-context-menu' : ''}`}
              style={{
                left: `${seg.startPercent}%`,
                width: `${seg.widthPercent}%`
              }}
              title={`${seg.displayName} (${seg.quality})${isReviewMode ? ' - Right click to change quality' : ''}`}
              onContextMenu={(e) => {
                if (isReviewMode && onSkillQualityChange) {
                  e.preventDefault();
                  e.stopPropagation();
                  setContextMenu({ x: e.clientX, y: e.clientY, skillIndex: seg.index });
                }
              }}
            >
              <span className="text-xs text-white px-1 truncate block mt-1 pointer-events-none">
                {seg.displayName}
              </span>
            </div>
          );
        })}

        {/* Trim handles in review mode */}
        {isReviewMode && (
          <>
            {/* Start trim handle */}
            <div
              className="absolute top-0 bottom-0 w-2 bg-green-500 opacity-75 cursor-ew-resize hover:opacity-100"
              style={{ left: `${getPositionFromFrame(startFrame)}%` }}
              onMouseDown={handleStartMouseDown}
            />
            {/* End trim handle */}
            <div
              className="absolute top-0 bottom-0 w-2 bg-orange-500 opacity-75 cursor-ew-resize hover:opacity-100"
              style={{ left: `${getPositionFromFrame(endFrame)}%` }}
              onMouseDown={handleEndMouseDown}
            />
            {/* Trimmed areas overlay */}
            {startFrame > 0 && (
              <div
                className="absolute top-0 bottom-0 bg-gray-900 opacity-30"
                style={{
                  left: 0,
                  width: `${getPositionFromFrame(startFrame)}%`
                }}
              />
            )}
            {endFrame < totalFrames - 1 && (
              <div
                className="absolute top-0 bottom-0 bg-gray-900 opacity-30"
                style={{
                  left: `${getPositionFromFrame(endFrame)}%`,
                  right: 0
                }}
              />
            )}
          </>
        )}
          </div>
        </div>
      </div>

      {/* Segment tracks - expanded view */}
      <AnimatePresence>
        {isExpanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="overflow-hidden"
          >
            {/* Add track button header */}
            {isReviewMode && (
              <div className="flex">
                <div className="w-32 flex-shrink-0 px-2 py-1 bg-gray-100 border-b border-r border-gray-200">
                  <span className="text-xs font-medium text-gray-700">Segments</span>
                </div>
                <div className="flex-1 px-2 py-1 bg-gray-100 border-b border-gray-200 text-right">
                  <button
                    onClick={handleAddTrack}
                    className="text-xs text-blue-600 hover:text-blue-800"
                  >
                    + Add Track
                  </button>
                </div>
              </div>
            )}

            {/* Render tracks with column layout */}
            {tracks.length === 0 && !isReviewMode ? (
              <div className="flex">
                <div className="w-32 flex-shrink-0 bg-gray-100 border-r border-b border-gray-200 p-2">
                  <span className="text-xs text-gray-500">No tracks</span>
                </div>
                <div className="flex-1 p-4 text-center text-gray-500 text-sm bg-gray-50 border-b border-gray-200">
                  No segment tracks defined for this episode.
                </div>
              </div>
            ) : (
              tracks.map((track, index) => (
                <div key={`${track.category}-${index}`} className="flex border-b border-gray-200">
                  {/* Track Label Column */}
                  <div className="w-32 flex-shrink-0 bg-gray-100 border-r border-gray-200">
                    <div className="flex items-center gap-1 px-2 py-1">
                      <div
                        className="w-3 h-3 rounded-full flex-shrink-0"
                        style={{ backgroundColor: track.color }}
                      />
                      {editingTrackIndex === index ? (
                        <input
                          type="text"
                          value={newTrackName}
                          onChange={(e) => setNewTrackName(e.target.value)}
                          onBlur={() => {
                            track.category = newTrackName;
                            setEditingTrackIndex(null);
                          }}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') {
                              track.category = newTrackName;
                              setEditingTrackIndex(null);
                            }
                          }}
                          className="px-1 py-0 text-xs border border-gray-300 rounded w-16"
                          autoFocus
                        />
                      ) : (
                        <span className="text-xs font-medium text-gray-700 truncate flex-1">
                          {track.category}
                        </span>
                      )}
                      {isReviewMode && (
                        <div className="flex items-center gap-0.5">
                          <button
                            onClick={() => {
                              setEditingTrackIndex(index);
                              setNewTrackName(track.category);
                            }}
                            className="p-0.5 hover:bg-gray-200 rounded"
                            title="Rename"
                          >
                            <PencilIcon className="w-3 h-3" />
                          </button>
                          <button
                            onClick={() => handleDeleteTrack(index)}
                            className="p-0.5 hover:bg-red-100 rounded text-red-600"
                            title="Delete"
                          >
                            <TrashIcon className="w-3 h-3" />
                          </button>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Segment Timeline Column */}
                  <div className="timeline-area flex-1 bg-gray-50">
                    <SegmentEditor
                      trackIndex={index}
                      segments={track.segments}
                      totalFrames={totalFrames}
                      currentFrame={isReviewMode ? currentFrame : effectiveStartFrame + currentFrame}
                      color={track.color}
                      locked={track.locked || !isReviewMode}
                      visible={track.visible}
                      onSegmentsChange={(newSegments) => handleTrackSegmentsChange(index, newSegments)}
                    />
                  </div>
                </div>
              ))
            )}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Unified cursor - positioned relative to timeline column */}
      <div
        className={`absolute top-0 bottom-0 z-50 pointer-events-none transition-all ${
          isDraggingPlayhead || isHoveringPlayhead ? 'bg-red-600 shadow-2xl' : 'bg-red-600 shadow-sm'
        }`}
        style={{
          left: `calc(8rem + (100% - 8rem) * ${(() => {
            // Use preview frame during dragging for smooth visual feedback
            const displayFrame = dragPreviewFrame !== null ? dragPreviewFrame : currentFrame;
            // Convert relative frame to absolute position
            const absoluteFrame = isReviewMode ? displayFrame : effectiveStartFrame + displayFrame;
            return Math.min(absoluteFrame / (totalFrames - 1), 0.999);
          })()})`,
          width: isDraggingPlayhead || isHoveringPlayhead ? '4px' : '2px',
          transition: isDraggingPlayhead ? 'none' : 'left 0.1s ease-out, width 0.15s ease-out, box-shadow 0.15s ease-out',
          boxShadow: isDraggingPlayhead ? '0 0 20px rgba(239, 68, 68, 0.6), 0 0 40px rgba(239, 68, 68, 0.3)' :
                      isHoveringPlayhead ? '0 0 10px rgba(239, 68, 68, 0.4)' : 'none'
        }}
      >
        {/* Wider hit area for easier dragging */}
        <div
          className="absolute top-0 bottom-0 -left-3 -right-3 pointer-events-auto"
          style={{ cursor: 'ew-resize' }}
          onMouseDown={handlePlayheadMouseDown}
          onMouseEnter={() => setIsHoveringPlayhead(true)}
          onMouseLeave={() => setIsHoveringPlayhead(false)}
        />
        <div
          className={`absolute -top-6 left-1/2 transform -translate-x-1/2 bg-red-600 text-white text-xs rounded whitespace-nowrap transition-all ${
            isDraggingPlayhead || isHoveringPlayhead ? 'px-2 py-1 font-semibold shadow-lg' : 'px-1 py-0.5'
          }`}
          style={{
            boxShadow: isDraggingPlayhead || isHoveringPlayhead ? '0 2px 8px rgba(0,0,0,0.3)' : 'none'
          }}
        >
          {dragPreviewFrame !== null ? dragPreviewFrame : currentFrame}
        </div>
      </div>

      {/* Context menu for skill quality */}
      {contextMenu && onSkillQualityChange && (
        <div
          className="fixed bg-white border border-gray-200 rounded-md shadow-lg py-1 z-[100]"
          style={{
            left: contextMenu.x,
            top: (() => {
              // Calculate menu height (5 items * ~40px + padding)
              const menuHeight = 210;
              const viewportHeight = window.innerHeight;
              const bottomPadding = 20; // Keep menu at least 20px from bottom

              // If menu would go below viewport, position it above the cursor
              if (contextMenu.y + menuHeight + bottomPadding > viewportHeight) {
                return Math.max(10, contextMenu.y - menuHeight); // Keep 10px from top edge
              }
              return contextMenu.y;
            })()
          }}
        >
          <button
            className="block w-full text-left px-4 py-2 text-sm hover:bg-gray-100"
            onClick={() => {
              onSkillQualityChange(contextMenu.skillIndex, 'smooth' as EpisodeQuality);
              setContextMenu(null);
            }}
          >
            <span className="inline-block w-3 h-3 bg-green-500 rounded-full mr-2" />
            Smooth
          </button>
          <button
            className="block w-full text-left px-4 py-2 text-sm hover:bg-gray-100"
            onClick={() => {
              onSkillQualityChange(contextMenu.skillIndex, 'corrected' as EpisodeQuality);
              setContextMenu(null);
            }}
          >
            <span className="inline-block w-3 h-3 bg-amber-500 rounded-full mr-2" />
            Corrected
          </button>
          <button
            className="block w-full text-left px-4 py-2 text-sm hover:bg-gray-100"
            onClick={() => {
              onSkillQualityChange(contextMenu.skillIndex, 'fail' as EpisodeQuality);
              setContextMenu(null);
            }}
          >
            <span className="inline-block w-3 h-3 bg-red-500 rounded-full mr-2" />
            Failed
          </button>
          <button
            className="block w-full text-left px-4 py-2 text-sm hover:bg-gray-100"
            onClick={() => {
              onSkillQualityChange(contextMenu.skillIndex, 'abort' as EpisodeQuality);
              setContextMenu(null);
            }}
          >
            <span className="inline-block w-3 h-3 bg-purple-500 rounded-full mr-2" />
            Aborted
          </button>
          <button
            className="block w-full text-left px-4 py-2 text-sm hover:bg-gray-100"
            onClick={() => {
              onSkillQualityChange(contextMenu.skillIndex, 'N/A' as EpisodeQuality);
              setContextMenu(null);
            }}
          >
            <span className="inline-block w-3 h-3 bg-gray-400 rounded-full mr-2" />
            Unlabelled
          </button>
        </div>
      )}
    </div>
  );
}
