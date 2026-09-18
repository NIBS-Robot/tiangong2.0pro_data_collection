'use client';

import { useRef, useState, useEffect, useCallback } from 'react';
import { motion } from 'framer-motion';
import { TrashIcon } from '@heroicons/react/24/outline';

interface Segment {
  start: number;
  end: number;
  id: string;
}

interface SegmentEditorProps {
  trackIndex: number;
  segments: Segment[];
  totalFrames: number;
  currentFrame: number;
  color: string;
  locked: boolean;
  visible: boolean;
  onSegmentsChange: (segments: Segment[]) => void;
  onFrameClick?: (frame: number) => void;
}

type DragMode = 'none' | 'create' | 'move' | 'resize-start' | 'resize-end';

interface DragPreview {
  segmentId: string;
  start: number;
  end: number;
}

export default function SegmentEditor({
  trackIndex: _trackIndex,
  segments,
  totalFrames,
  currentFrame,
  color,
  locked,
  visible,
  onSegmentsChange,
  onFrameClick: _onFrameClick
}: SegmentEditorProps) {
  const trackRef = useRef<HTMLDivElement>(null);
  const [dragMode, setDragMode] = useState<DragMode>('none');
  const [draggedSegment, setDraggedSegment] = useState<Segment | null>(null);
  const [dragStartFrame, setDragStartFrame] = useState<number>(0);
  const [dragCurrentFrame, setDragCurrentFrame] = useState<number>(0);
  const [hoveredSegmentId, setHoveredSegmentId] = useState<string | null>(null);
  const [selectedSegmentId, setSelectedSegmentId] = useState<string | null>(null);
  const [dragPreview, setDragPreview] = useState<DragPreview | null>(null);
  const [hoveredEdge, setHoveredEdge] = useState<{ segmentId: string; edge: 'start' | 'end' } | null>(null);
  const pendingChangeRef = useRef<{ segments: Segment[] } | null>(null);
  const [contextMenu, setContextMenu] = useState<{ x: number; y: number; segmentId: string } | null>(null);

  // Calculate frame from mouse position
  const getFrameFromPosition = useCallback((clientX: number): number => {
    if (!trackRef.current) return 0;
    const rect = trackRef.current.getBoundingClientRect();
    const x = clientX - rect.left;
    const percentage = Math.max(0, Math.min(1, x / rect.width));
    return Math.floor(percentage * (totalFrames - 1));
  }, [totalFrames]);

  // Calculate position for frame
  const getPositionForFrame = (frame: number): string => {
    return `${(frame / (totalFrames - 1)) * 100}%`;
  };

  // Calculate width for segment
  const getSegmentWidth = (start: number, end: number): string => {
    return `${((end - start + 1) / totalFrames) * 100}%`;
  };

  // Check if a frame range overlaps with existing segments
  const hasOverlap = useCallback((start: number, end: number, excludeId?: string): boolean => {
    return segments.some(seg => {
      if (seg.id === excludeId) return false;
      return !(end < seg.start || start > seg.end);
    });
  }, [segments]);

  // Handle mouse down on track (start creating segment)
  const handleTrackMouseDown = useCallback((e: React.MouseEvent) => {
    if (locked || !visible) return;

    // Don't create segments if context menu is open
    if (contextMenu) {
      setContextMenu(null);
      return;
    }

    const target = e.target as HTMLElement;
    if (target.dataset.segment) return; // Clicking on existing segment

    const frame = getFrameFromPosition(e.clientX);

    // Check if clicking in empty space
    const clickedSegment = segments.find(seg => frame >= seg.start && frame <= seg.end);
    if (!clickedSegment) {
      setDragMode('create');
      setDragStartFrame(frame);
      setDragCurrentFrame(frame);
      e.preventDefault();
    }
  }, [locked, visible, segments, contextMenu, getFrameFromPosition]);

  // Handle mouse down on segment edge handles
  const handleEdgeMouseDown = useCallback((e: React.MouseEvent, segment: Segment, edge: 'start' | 'end') => {
    if (locked) return;

    e.stopPropagation();
    setDragMode(edge === 'start' ? 'resize-start' : 'resize-end');
    setDraggedSegment(segment);
    setSelectedSegmentId(segment.id);
    setDragPreview({ segmentId: segment.id, start: segment.start, end: segment.end });
    e.preventDefault();
  }, [locked]);

  // Handle mouse down on segment body
  const handleSegmentMouseDown = useCallback((e: React.MouseEvent, segment: Segment) => {
    if (locked) return;

    // Check if clicking on edge handles
    const target = e.target as HTMLElement;
    if (target.dataset.edge) return;

    e.stopPropagation();
    setSelectedSegmentId(segment.id);

    const frame = getFrameFromPosition(e.clientX);

    // Clicked in middle - move mode
    setDragMode('move');
    setDragStartFrame(frame - segment.start); // Store offset
    setDraggedSegment(segment);
    setDragPreview({ segmentId: segment.id, start: segment.start, end: segment.end });
    e.preventDefault();
  }, [locked, getFrameFromPosition]);

  // Handle global mouse move
  useEffect(() => {
    if (dragMode === 'none') return;

    const handleMouseMove = (e: MouseEvent) => {
      const frame = getFrameFromPosition(e.clientX);

      if (dragMode === 'create') {
        setDragCurrentFrame(frame);
      } else if (draggedSegment && dragPreview) {
        let newStart = dragPreview.start;
        let newEnd = dragPreview.end;

        if (dragMode === 'move') {
          const width = draggedSegment.end - draggedSegment.start;
          newStart = frame - dragStartFrame;
          newEnd = newStart + width;

          // Clamp to bounds
          if (newStart < 0) {
            newStart = 0;
            newEnd = width;
          }
          if (newEnd >= totalFrames) {
            newEnd = totalFrames - 1;
            newStart = newEnd - width;
          }
        } else if (dragMode === 'resize-start') {
          newStart = Math.min(frame, draggedSegment.end - 1);
          newStart = Math.max(0, newStart);
        } else if (dragMode === 'resize-end') {
          newEnd = Math.max(frame, draggedSegment.start + 1);
          newEnd = Math.min(totalFrames - 1, newEnd);
        }

        // Check for overlaps and update preview
        if (!hasOverlap(newStart, newEnd, draggedSegment.id)) {
          setDragPreview({ segmentId: draggedSegment.id, start: newStart, end: newEnd });

          // Store pending change for mouse up
          const updatedSegments = [...segments];
          const segmentIndex = updatedSegments.findIndex(s => s.id === draggedSegment.id);
          if (segmentIndex !== -1) {
            updatedSegments[segmentIndex] = {
              ...draggedSegment,
              start: newStart,
              end: newEnd
            };
            pendingChangeRef.current = { segments: updatedSegments };
          }
        }
      }
    };

    const handleMouseUp = () => {
      if (dragMode === 'create') {
        const start = Math.min(dragStartFrame, dragCurrentFrame);
        const end = Math.max(dragStartFrame, dragCurrentFrame);

        // Only create if it's at least 1 frame and no overlap
        if (end >= start && !hasOverlap(start, end)) {
          const newSegment: Segment = {
            id: `seg-${Date.now()}-${Math.random()}`,
            start,
            end
          };
          onSegmentsChange([...segments, newSegment]);
        }
      } else if (pendingChangeRef.current) {
        // Apply the pending change on mouse up
        onSegmentsChange(pendingChangeRef.current.segments);
        pendingChangeRef.current = null;
      }

      setDragMode('none');
      setDraggedSegment(null);
      setDragPreview(null);
    };

    document.addEventListener('mousemove', handleMouseMove);
    document.addEventListener('mouseup', handleMouseUp);

    return () => {
      document.removeEventListener('mousemove', handleMouseMove);
      document.removeEventListener('mouseup', handleMouseUp);
    };
  }, [dragMode, draggedSegment, dragStartFrame, dragCurrentFrame, dragPreview, segments, totalFrames, getFrameFromPosition, hasOverlap, onSegmentsChange]);

  // Handle segment deletion
  const handleDeleteSegment = useCallback((segmentId: string) => {
    onSegmentsChange(segments.filter(s => s.id !== segmentId));
    setSelectedSegmentId(null);
    setContextMenu(null);
  }, [segments, onSegmentsChange]);

  // Handle right click on segment
  const handleSegmentContextMenu = useCallback((e: React.MouseEvent, segment: Segment) => {
    if (locked) return;
    e.preventDefault();
    e.stopPropagation();
    setSelectedSegmentId(segment.id);
    setContextMenu({ x: e.clientX, y: e.clientY, segmentId: segment.id });
  }, [locked]);

  // Close context menu when clicking outside
  useEffect(() => {
    const handleClickOutside = () => setContextMenu(null);
    if (contextMenu) {
      document.addEventListener('click', handleClickOutside);
      return () => document.removeEventListener('click', handleClickOutside);
    }
  }, [contextMenu]);

  // Handle keyboard events
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (selectedSegmentId && (e.key === 'Delete' || e.key === 'Backspace')) {
        // Prevent deletion if user is typing in an input field
        const target = e.target as HTMLElement;
        if (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA') return;

        if (!locked) {
          e.preventDefault();
          handleDeleteSegment(selectedSegmentId);
        }
      }
    };

    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [selectedSegmentId, locked, handleDeleteSegment]);

  return (
    <>
      <style jsx>{`
        @keyframes pulse {
          0%, 100% { opacity: 0.6; }
          50% { opacity: 0.8; }
        }
      `}</style>
      <div
        ref={trackRef}
        className="relative h-8 bg-gray-100 cursor-crosshair select-none"
        onMouseDown={handleTrackMouseDown}
      >

      {/* Render existing segments */}
      {visible && segments.map(segment => {
        // Use preview position if this segment is being dragged
        const isBeingDragged = dragPreview?.segmentId === segment.id;
        const displayStart = isBeingDragged ? dragPreview.start : segment.start;
        const displayEnd = isBeingDragged ? dragPreview.end : segment.end;

        return (
          <motion.div
            key={segment.id}
            data-segment={segment.id}
            className={`absolute top-1 bottom-1 rounded ${
              selectedSegmentId === segment.id ? 'ring-2 ring-blue-500 z-20' : ''
            } ${hoveredSegmentId === segment.id && !isBeingDragged ? 'brightness-110' : ''}`}
            style={{
              left: getPositionForFrame(displayStart),
              width: getSegmentWidth(displayStart, displayEnd),
              backgroundColor: color,
              opacity: locked ? 0.5 : isBeingDragged ? 0.9 : selectedSegmentId === segment.id ? 1 : 0.8,
              cursor: locked ? 'not-allowed' : isBeingDragged ? 'grabbing' : 'grab',
              transition: isBeingDragged ? 'none' : 'left 0.15s ease-out, width 0.15s ease-out, opacity 0.15s ease-out',
              boxShadow: isBeingDragged ? `0 0 15px ${color}66, 0 0 30px ${color}33` :
                         selectedSegmentId === segment.id ? `0 0 8px ${color}44` : 'none'
            }}
            onMouseDown={(e) => handleSegmentMouseDown(e, segment)}
            onContextMenu={(e) => handleSegmentContextMenu(e, segment)}
            onMouseEnter={() => setHoveredSegmentId(segment.id)}
            onMouseLeave={() => setHoveredSegmentId(null)}
            whileHover={!locked && !isBeingDragged ? { opacity: 1 } : {}}
            title={`Frames ${displayStart}-${displayEnd}${!locked ? ' (Right-click for options)' : ''}`}
          >
            {/* Edge resize handles - only show in review mode (not locked) */}
            {!locked && (
              <>
                {/* Start edge handle */}
                <div
                  data-edge="start"
                  className={`absolute left-0 top-0 bottom-0 ${
                    hoveredEdge?.segmentId === segment.id && hoveredEdge.edge === 'start'
                      ? 'w-3 bg-white/30'
                      : 'w-2'
                  } cursor-ew-resize transition-all hover:bg-white/20`}
                  style={{
                    boxShadow: hoveredEdge?.segmentId === segment.id && hoveredEdge.edge === 'start'
                      ? 'inset 0 0 10px rgba(255,255,255,0.5)'
                      : 'none'
                  }}
                  onMouseDown={(e) => handleEdgeMouseDown(e, segment, 'start')}
                  onMouseEnter={() => setHoveredEdge({ segmentId: segment.id, edge: 'start' })}
                  onMouseLeave={() => setHoveredEdge(null)}
                />
                {/* End edge handle */}
                <div
                  data-edge="end"
                  className={`absolute right-0 top-0 bottom-0 ${
                    hoveredEdge?.segmentId === segment.id && hoveredEdge.edge === 'end'
                      ? 'w-3 bg-white/30'
                      : 'w-2'
                  } cursor-ew-resize transition-all hover:bg-white/20`}
                  style={{
                    boxShadow: hoveredEdge?.segmentId === segment.id && hoveredEdge.edge === 'end'
                      ? 'inset 0 0 10px rgba(255,255,255,0.5)'
                      : 'none'
                  }}
                  onMouseDown={(e) => handleEdgeMouseDown(e, segment, 'end')}
                  onMouseEnter={() => setHoveredEdge({ segmentId: segment.id, edge: 'end' })}
                  onMouseLeave={() => setHoveredEdge(null)}
                />
                {/* Visual indicators when dragging edges */}
                {isBeingDragged && dragMode === 'resize-start' && (
                  <div className="absolute left-0 top-1/2 -translate-y-1/2 -translate-x-full bg-black text-white text-xs px-1 rounded">
                    {displayStart}
                  </div>
                )}
                {isBeingDragged && dragMode === 'resize-end' && (
                  <div className="absolute right-0 top-1/2 -translate-y-1/2 translate-x-full bg-black text-white text-xs px-1 rounded">
                    {displayEnd}
                  </div>
                )}
              </>
            )}
          </motion.div>
        );
      })}

      {/* Creation preview */}
      {dragMode === 'create' && (
        <div
          className="absolute top-1 bottom-1 rounded pointer-events-none transition-opacity"
          style={{
            left: getPositionForFrame(Math.min(dragStartFrame, dragCurrentFrame)),
            width: getSegmentWidth(
              Math.min(dragStartFrame, dragCurrentFrame),
              Math.max(dragStartFrame, dragCurrentFrame)
            ),
            backgroundColor: color,
            opacity: 0.6,
            border: '2px dashed white',
            boxShadow: `0 0 10px ${color}66, 0 0 20px ${color}33`,
            animation: 'pulse 1.5s ease-in-out infinite'
          }}
        >
          {/* Show frame range labels */}
          <div className="absolute -top-5 left-0 bg-black text-white text-xs px-1 rounded whitespace-nowrap">
            {Math.min(dragStartFrame, dragCurrentFrame)}
          </div>
          <div className="absolute -top-5 right-0 bg-black text-white text-xs px-1 rounded whitespace-nowrap">
            {Math.max(dragStartFrame, dragCurrentFrame)}
          </div>
          {/* Center label showing frame count */}
          <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 bg-black/80 text-white text-xs px-2 py-0.5 rounded whitespace-nowrap">
            {Math.abs(dragCurrentFrame - dragStartFrame) + 1} frames
          </div>
        </div>
      )}

      {/* Context menu for segment actions */}
      {contextMenu && (
        <div
          className="fixed bg-white border border-gray-200 rounded-md shadow-lg py-1 z-[100]"
          style={{
            left: contextMenu.x,
            top: (() => {
              // Calculate menu height (1 item * ~40px + padding)
              const menuHeight = 50;
              const viewportHeight = window.innerHeight;
              // If menu would go below viewport, position it above the cursor
              if (contextMenu.y + menuHeight > viewportHeight) {
                return Math.max(10, contextMenu.y - menuHeight);
              }
              return contextMenu.y;
            })()
          }}
          onMouseDown={(e) => e.stopPropagation()}
          onClick={(e) => e.stopPropagation()}
        >
          <button
            className="flex items-center gap-2 w-full text-left px-4 py-2 text-sm hover:bg-gray-100 text-red-600 hover:text-red-700"
            onClick={() => handleDeleteSegment(contextMenu.segmentId)}
          >
            <TrashIcon className="w-4 h-4" />
            Delete Segment
          </button>
        </div>
      )}

      </div>
    </>
  );
}
