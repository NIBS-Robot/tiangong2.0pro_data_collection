'use client';

import { useRef, useState, useEffect, useCallback } from 'react';
import { motion } from 'framer-motion';

interface VideoTimelineSliderProps {
  currentFrame: number;
  totalFrames: number;
  startFrame: number;
  endFrame: number;
  onFrameChange: (frame: number) => void;
  onRangeChange: (start: number, end: number) => void;
  isReviewMode: boolean;
  episodeId?: string;
  absoluteStartFrame?: number;
  onHoverFrameChange?: (frame: number | null) => void;
  hoverFrame?: number | null;
}

export default function VideoTimelineSlider({
  currentFrame,
  totalFrames,
  startFrame,
  endFrame,
  onFrameChange,
  onRangeChange,
  isReviewMode,
  episodeId: _episodeId, // eslint-disable-line @typescript-eslint/no-unused-vars
  absoluteStartFrame = 0,
  onHoverFrameChange,
  hoverFrame
}: VideoTimelineSliderProps) {
  const sliderRef = useRef<HTMLDivElement>(null);
  const [isDraggingPlayhead, setIsDraggingPlayhead] = useState(false);
  const [isDraggingStart, setIsDraggingStart] = useState(false);
  const [isDraggingEnd, setIsDraggingEnd] = useState(false);
  const [localStartFrame, setLocalStartFrame] = useState(startFrame);
  const [localEndFrame, setLocalEndFrame] = useState(endFrame);
  const [hoverPosition, setHoverPosition] = useState<number | null>(null);

  // Update local state when props change
  useEffect(() => {
    setLocalStartFrame(startFrame);
    setLocalEndFrame(endFrame);
  }, [startFrame, endFrame]);

  const getFrameFromPosition = useCallback((clientX: number): number => {
    if (!sliderRef.current) return 0;

    const rect = sliderRef.current.getBoundingClientRect();
    const x = clientX - rect.left;
    const percentage = Math.max(0, Math.min(1, x / rect.width));
    return Math.floor(percentage * (totalFrames - 1));
  }, [totalFrames]);

  const getPositionFromFrame = useCallback((frame: number): number => {
    return (frame / (totalFrames - 1)) * 100;
  }, [totalFrames]);

  // Handle playhead drag
  const handlePlayheadMouseDown = useCallback((e: React.MouseEvent) => {
    if (isReviewMode) return;

    const frame = getFrameFromPosition(e.clientX);
    onFrameChange(frame);
    setIsDraggingPlayhead(true);
    e.preventDefault();
    e.stopPropagation();
  }, [isReviewMode, getFrameFromPosition, onFrameChange]);

  // Handle start handle drag
  const handleStartMouseDown = useCallback((e: React.MouseEvent) => {
    if (!isReviewMode) return;
    setIsDraggingStart(true);
    e.preventDefault();
    e.stopPropagation();
  }, [isReviewMode]);

  // Handle end handle drag
  const handleEndMouseDown = useCallback((e: React.MouseEvent) => {
    if (!isReviewMode) return;
    setIsDraggingEnd(true);
    e.preventDefault();
    e.stopPropagation();
  }, [isReviewMode]);

  // Handle timeline click (when not dragging handles)
  const handleTimelineClick = useCallback((e: React.MouseEvent) => {
    if (isDraggingStart || isDraggingEnd || isReviewMode) return;

    const frame = getFrameFromPosition(e.clientX);
    onFrameChange(frame);
  }, [isDraggingStart, isDraggingEnd, isReviewMode, getFrameFromPosition, onFrameChange]);

  // Handle mouse move for all drag operations
  useEffect(() => {
    const handleMouseMove = (e: MouseEvent) => {
      if (isDraggingPlayhead) {
        const frame = getFrameFromPosition(e.clientX);
        onFrameChange(frame);
      } else if (isDraggingStart) {
        const frame = getFrameFromPosition(e.clientX);
        const newStart = Math.max(0, Math.min(frame, localEndFrame - 1));
        setLocalStartFrame(newStart);
      } else if (isDraggingEnd) {
        const frame = getFrameFromPosition(e.clientX);
        const newEnd = Math.min(totalFrames - 1, Math.max(frame, localStartFrame + 1));
        setLocalEndFrame(newEnd);
      }
    };

    const handleMouseUp = () => {
      if (isDraggingStart || isDraggingEnd) {
        onRangeChange(localStartFrame, localEndFrame);
      }
      setIsDraggingPlayhead(false);
      setIsDraggingStart(false);
      setIsDraggingEnd(false);
    };

    if (isDraggingPlayhead || isDraggingStart || isDraggingEnd) {
      document.addEventListener('mousemove', handleMouseMove);
      document.addEventListener('mouseup', handleMouseUp);
      return () => {
        document.removeEventListener('mousemove', handleMouseMove);
        document.removeEventListener('mouseup', handleMouseUp);
      };
    }
  }, [
    isDraggingPlayhead,
    isDraggingStart,
    isDraggingEnd,
    getFrameFromPosition,
    onFrameChange,
    onRangeChange,
    localStartFrame,
    localEndFrame,
    totalFrames
  ]);

  // Handle hover for preview
  const handleMouseMove = useCallback((e: React.MouseEvent) => {
    if (!isDraggingStart && !isDraggingEnd && !isDraggingPlayhead) {
      const frame = getFrameFromPosition(e.clientX);
      setHoverPosition(frame);
      if (onHoverFrameChange) {
        onHoverFrameChange(frame);
      }
    }
  }, [getFrameFromPosition, isDraggingStart, isDraggingEnd, isDraggingPlayhead, onHoverFrameChange]);

  const handleMouseLeave = useCallback(() => {
    setHoverPosition(null);
    if (onHoverFrameChange) {
      onHoverFrameChange(null);
    }
  }, [onHoverFrameChange]);

  // Calculate positions
  const currentPercentage = getPositionFromFrame(currentFrame);
  const startPercentage = getPositionFromFrame(localStartFrame);
  const endPercentage = getPositionFromFrame(localEndFrame);
  // Use external hover frame if provided, otherwise use local
  const effectiveHoverFrame = hoverFrame !== undefined ? hoverFrame : hoverPosition;
  const hoverPercentage = effectiveHoverFrame !== null ? getPositionFromFrame(effectiveHoverFrame) : null;

  // Generate timeline ticks
  const generateTicks = () => {
    const ticks = [];
    const tickCount = Math.min(10, totalFrames);
    const step = totalFrames / tickCount;

    for (let i = 0; i <= tickCount; i++) {
      const frame = Math.floor(i * step);
      const percentage = getPositionFromFrame(frame);
      ticks.push({ frame, percentage });
    }
    return ticks;
  };

  const ticks = generateTicks();

  return (
    <div className="flex-1 flex items-center gap-3">
      {/* Frame counter */}
      <div className="text-sm text-gray-600 whitespace-nowrap min-w-0">
        <div className="font-mono">
          {String(currentFrame + 1).padStart(4, '0')} / {String(totalFrames).padStart(4, '0')}
        </div>
      </div>

      {/* Timeline container */}
      <div className="flex-1 relative py-2">
        {/* Timeline track */}
        <div
          ref={sliderRef}
          className={`relative h-6 bg-white rounded border border-gray-300 overflow-hidden shadow-inner ${
            !isReviewMode ? 'cursor-pointer' : ''
          }`}
          onClick={handleTimelineClick}
          onMouseMove={handleMouseMove}
          onMouseLeave={handleMouseLeave}
        >
          {/* Timeline ticks */}
          <div className="absolute inset-0 pointer-events-none">
            {ticks.map((tick, index) => (
              <div
                key={index}
                className="absolute top-0 bottom-0 w-px bg-gray-300"
                style={{ left: `${tick.percentage}%` }}
              />
            ))}
          </div>

          {/* Hover preview */}
          {hoverPercentage !== null && !isReviewMode && (
            <div
              className="absolute top-0 bottom-0 w-0.5 bg-blue-400 opacity-80 pointer-events-none"
              style={{ left: `${hoverPercentage}%` }}
            />
          )}

          {/* Review mode range visualization */}
          {isReviewMode && (
            <>
              {/* Dimmed areas outside effective range */}
              <div
                className="absolute inset-0 bg-black bg-opacity-50"
                style={{
                  background: `linear-gradient(90deg,
                    rgba(0,0,0,0.6) 0%,
                    rgba(0,0,0,0.6) ${startPercentage}%,
                    transparent ${startPercentage}%,
                    transparent ${endPercentage}%,
                    rgba(0,0,0,0.6) ${endPercentage}%,
                    rgba(0,0,0,0.6) 100%)`
                }}
              />

              {/* Active range highlight */}
              <div
                className="absolute top-0 bottom-0 bg-blue-400 bg-opacity-40"
                style={{
                  left: `${startPercentage}%`,
                  width: `${endPercentage - startPercentage}%`
                }}
              />
            </>
          )}

          {/* Progress fill */}
          <div
            className="absolute top-0 bottom-0 bg-blue-500 opacity-60 transition-all duration-75"
            style={{ width: `${currentPercentage}%` }}
          />

          {/* Playhead */}
          <motion.div
            className={`absolute top-0 bottom-0 w-0.5 bg-red-500 cursor-pointer ${
              isDraggingPlayhead ? 'shadow-lg' : ''
            }`}
            style={{ left: `${currentPercentage}%` }}
            onMouseDown={handlePlayheadMouseDown}
            whileHover={{ scaleX: 2 }}
            animate={{
              boxShadow: isDraggingPlayhead
                ? '0 0 0 4px rgba(239, 68, 68, 0.3)'
                : '0 0 0 0px rgba(239, 68, 68, 0)'
            }}
          >
            {/* Playhead handle */}
            <div className="absolute -top-1 -left-1.5 w-3 h-8 bg-red-500 rounded-sm shadow-sm">
              <div className="absolute inset-x-0 top-0 h-2 bg-red-600 rounded-t-sm" />
            </div>
          </motion.div>

          {/* Range handles (review mode only) */}
          {isReviewMode && (
            <>
              {/* Start handle */}
              <motion.div
                className={`absolute top-0 bottom-0 w-2 bg-green-500 cursor-ew-resize ${
                  isDraggingStart ? 'z-20' : 'z-10'
                }`}
                style={{ left: `calc(${startPercentage}% - 4px)` }}
                onMouseDown={handleStartMouseDown}
                whileHover={{ scaleX: 1.5 }}
                animate={{
                  boxShadow: isDraggingStart
                    ? '0 0 0 4px rgba(34, 197, 94, 0.3)'
                    : '0 0 0 0px rgba(34, 197, 94, 0)'
                }}
              >
                <div className="absolute -top-1 left-0 w-2 h-8 bg-green-600 rounded-l-sm shadow-sm">
                  <div className="absolute inset-0 flex items-center justify-center">
                    <div className="w-0.5 h-4 bg-white opacity-70" />
                  </div>
                </div>
              </motion.div>

              {/* End handle */}
              <motion.div
                className={`absolute top-0 bottom-0 w-2 bg-orange-500 cursor-ew-resize ${
                  isDraggingEnd ? 'z-20' : 'z-10'
                }`}
                style={{ left: `calc(${endPercentage}% - 4px)` }}
                onMouseDown={handleEndMouseDown}
                whileHover={{ scaleX: 1.5 }}
                animate={{
                  boxShadow: isDraggingEnd
                    ? '0 0 0 4px rgba(234, 88, 12, 0.3)'
                    : '0 0 0 0px rgba(234, 88, 12, 0)'
                }}
              >
                <div className="absolute -top-1 left-0 w-2 h-8 bg-orange-600 rounded-r-sm shadow-sm">
                  <div className="absolute inset-0 flex items-center justify-center">
                    <div className="w-0.5 h-4 bg-white opacity-70" />
                  </div>
                </div>
              </motion.div>
            </>
          )}
        </div>

        {/* Frame numbers below timeline */}
        <div className="absolute -bottom-1 inset-x-0 h-4">
          {ticks.map((tick, index) => (
            <div
              key={index}
              className="absolute text-xs text-gray-500 transform -translate-x-1/2"
              style={{ left: `${tick.percentage}%` }}
            >
              {tick.frame + 1}
            </div>
          ))}
        </div>
      </div>

      {/* Frame info */}
      <div className="text-xs text-gray-500 whitespace-nowrap min-w-0">
        {isReviewMode ? (
          <div className="text-right font-mono">
            <div className="text-green-600">▶ {localStartFrame + 1}</div>
            <div className="text-orange-600">◀ {localEndFrame + 1}</div>
          </div>
        ) : (
          <div className="font-mono">
            Abs: {absoluteStartFrame + currentFrame + 1}
          </div>
        )}
      </div>
    </div>
  );
}
