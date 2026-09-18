'use client';

import { useRef, useState, useEffect, useCallback, useMemo } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { FrameLabel, EpisodeQuality } from '@/types/api';
import { CheckCircleIcon, XCircleIcon, WrenchIcon, XMarkIcon, MinusCircleIcon } from '@heroicons/react/24/solid';

interface UnifiedTimelineSliderProps {
  currentFrame: number;
  totalFrames: number;
  startFrame: number;
  endFrame: number;
  onFrameChange: (frame: number) => void;
  onRangeChange: (start: number, end: number) => void;
  isReviewMode: boolean;
  episodeId?: string;
  absoluteStartFrame?: number;
  frameLabels?: FrameLabel | null;
  effectiveStartFrame?: number;
  effectiveEndFrame?: number;
  onSkillQualityChange?: (skillIndex: number, newQuality: EpisodeQuality) => void;
  modifiedSkillQualities?: Record<number, EpisodeQuality>;
}

// Color palette based on quality with alternating opacity for distinction
const getSkillColor = (skillIndex: number, quality: string, prevQuality?: string | null): { bg: string; border: string; opacity: string } => {
  // Base colors for each quality type
  const qualityColors = {
    smooth: { bg: 'bg-green-500', border: 'border-green-700' },
    corrected: { bg: 'bg-amber-500', border: 'border-amber-700' },
    fail: { bg: 'bg-red-500', border: 'border-red-700' },
    abort: { bg: 'bg-purple-500', border: 'border-purple-700' },
    'N/A': { bg: 'bg-gray-400', border: 'border-gray-600' }
  };

  const baseColor = qualityColors[quality as keyof typeof qualityColors] || qualityColors['N/A'];

  // Alternate opacity for adjacent skills with same quality
  // Use 3 different opacity levels that cycle
  const opacityLevels = ['opacity-100', 'opacity-85', 'opacity-70'];
  const opacityIndex = skillIndex % 3;

  // If previous skill has same quality, ensure we use different opacity
  let opacity = opacityLevels[opacityIndex];
  if (prevQuality === quality) {
    // Make sure adjacent same-quality skills have different opacity
    opacity = opacityLevels[(opacityIndex + 1) % 3];
  }

  return {
    ...baseColor,
    opacity
  };
};

// Get skill display name (last part after the last dot)
const getSkillDisplayName = (skillName: string): string => {
  const parts = skillName.split('.');
  const lastPart = parts[parts.length - 1];
  // Remove hash suffix if present
  return lastPart.split('_').slice(0, -1).join('_') || lastPart;
};

export default function UnifiedTimelineSlider({
  currentFrame,
  totalFrames,
  startFrame,
  endFrame,
  onFrameChange,
  onRangeChange,
  isReviewMode,
  absoluteStartFrame = 0,
  frameLabels,
  effectiveStartFrame = 0,
  effectiveEndFrame,
  onSkillQualityChange,
  modifiedSkillQualities = {}
}: UnifiedTimelineSliderProps) {
  const sliderRef = useRef<HTMLDivElement>(null);
  const [isDraggingPlayhead, setIsDraggingPlayhead] = useState(false);
  const [isDraggingStart, setIsDraggingStart] = useState(false);
  const [isDraggingEnd, setIsDraggingEnd] = useState(false);
  const [localStartFrame, setLocalStartFrame] = useState(startFrame);
  const [localEndFrame, setLocalEndFrame] = useState(endFrame);
  const [hoverPosition, setHoverPosition] = useState<number | null>(null);
  const [selectedSkillIndex, setSelectedSkillIndex] = useState<number | null>(null);
  const [contextMenuPosition, setContextMenuPosition] = useState<{ x: number; y: number } | null>(null);

  const effectiveEnd = effectiveEndFrame ?? totalFrames - 1;

  // Update local state when props change
  useEffect(() => {
    setLocalStartFrame(startFrame);
    setLocalEndFrame(endFrame);
  }, [startFrame, endFrame]);

  // Calculate skill segments based on breakpoints
  const skillSegments = useMemo(() => {
    if (!frameLabels?.skill) return [];

    const { skill_sequence, skill_quality, breakpoints } = frameLabels.skill;
    const segments = [];
    let startFrame = 0;

    for (let i = 0; i < skill_sequence.length; i++) {
      const endFrame = i < breakpoints.length ? breakpoints[i] : totalFrames - 1;
      // Use modified quality if available, otherwise use original
      const quality = modifiedSkillQualities[i] || skill_quality[i] || 'N/A';
      const prevQuality = i > 0 ? (modifiedSkillQualities[i-1] || skill_quality[i-1] || 'N/A') : null;

      segments.push({
        skillName: skill_sequence[i],
        displayName: getSkillDisplayName(skill_sequence[i]),
        quality,
        prevQuality,
        startFrame,
        endFrame,
        startPercent: (startFrame / (totalFrames - 1)) * 100,
        widthPercent: ((endFrame - startFrame) / (totalFrames - 1)) * 100,
        index: i,
        isModified: i in modifiedSkillQualities
      });

      startFrame = endFrame;
    }

    return segments;
  }, [frameLabels, totalFrames, modifiedSkillQualities]);

  // Find current skill
  const currentSkill = useMemo(() => {
    const actualFrame = isReviewMode ? currentFrame : effectiveStartFrame + currentFrame;
    return skillSegments.find(seg =>
      actualFrame >= seg.startFrame && actualFrame < seg.endFrame
    );
  }, [currentFrame, skillSegments, isReviewMode, effectiveStartFrame]);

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

  // Handle playhead drag - allow in both modes
  const handlePlayheadMouseDown = useCallback((e: React.MouseEvent) => {
    const frame = getFrameFromPosition(e.clientX);
    onFrameChange(frame);
    setIsDraggingPlayhead(true);
    e.preventDefault();
    e.stopPropagation();
  }, [getFrameFromPosition, onFrameChange]);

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
    if (isDraggingStart || isDraggingEnd) return;

    const frame = getFrameFromPosition(e.clientX);
    onFrameChange(frame);
  }, [isDraggingStart, isDraggingEnd, getFrameFromPosition, onFrameChange]);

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
    }
  }, [getFrameFromPosition, isDraggingStart, isDraggingEnd, isDraggingPlayhead]);

  const handleMouseLeave = useCallback(() => {
    setHoverPosition(null);
  }, []);

  // Handle skill segment right-click in review mode
  const handleSkillRightClick = useCallback((e: React.MouseEvent, skillIndex: number) => {
    e.preventDefault();
    e.stopPropagation();

    if (!isReviewMode || !onSkillQualityChange) return;

    setSelectedSkillIndex(skillIndex);
    setContextMenuPosition({
      x: e.clientX,
      y: e.clientY
    });
  }, [isReviewMode, onSkillQualityChange]);

  // Handle quality selection
  const handleQualitySelect = useCallback((quality: EpisodeQuality) => {
    if (selectedSkillIndex !== null && onSkillQualityChange) {
      onSkillQualityChange(selectedSkillIndex, quality);
      setSelectedSkillIndex(null);
      setContextMenuPosition(null);
    }
  }, [selectedSkillIndex, onSkillQualityChange]);

  // Close context menu when clicking outside
  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (contextMenuPosition !== null) {
        const target = e.target as HTMLElement;
        if (!target.closest('.context-menu')) {
          setSelectedSkillIndex(null);
          setContextMenuPosition(null);
        }
      }
    };

    const handleEscape = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && contextMenuPosition !== null) {
        setSelectedSkillIndex(null);
        setContextMenuPosition(null);
      }
    };

    if (contextMenuPosition !== null) {
      document.addEventListener('mousedown', handleClickOutside);
      document.addEventListener('keydown', handleEscape);
      return () => {
        document.removeEventListener('mousedown', handleClickOutside);
        document.removeEventListener('keydown', handleEscape);
      };
    }
  }, [contextMenuPosition]);

  // Calculate positions
  const currentPercentage = getPositionFromFrame(currentFrame);
  const startPercentage = getPositionFromFrame(localStartFrame);
  const endPercentage = getPositionFromFrame(localEndFrame);
  const hoverPercentage = hoverPosition !== null ? getPositionFromFrame(hoverPosition) : null;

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
      {/* Frame counter and skill info */}
      <div className="text-sm text-gray-600 whitespace-nowrap min-w-0">
        <div className="font-mono">
          {String(currentFrame + 1).padStart(4, '0')} / {String(totalFrames).padStart(4, '0')}
        </div>
        {currentSkill && (
          <div className="mt-1">
            <span className={`px-1.5 py-0.5 rounded text-white text-xs font-medium ${getSkillColor(currentSkill.index, currentSkill.quality, currentSkill.prevQuality).bg}`}>
              {currentSkill.displayName}
            </span>
          </div>
        )}
      </div>

      {/* Combined Timeline container */}
      <div className="flex-1 relative py-2">
        {/* Stacked timeline tracks */}
        <div className="relative space-y-0">
          {/* Skill Timeline Bar - Top (expanded in review mode) */}
          {frameLabels?.skill && skillSegments.length > 0 && (
            <div
              className={`relative ${isReviewMode ? 'h-8' : 'h-4'} bg-white rounded-t border border-b-0 border-gray-300 overflow-hidden ${
                !isReviewMode ? 'cursor-pointer' : ''
              }`}
              onClick={handleTimelineClick}
              onMouseMove={handleMouseMove}
              onMouseLeave={handleMouseLeave}
            >
              {/* Skill Segments (clickable in review mode) */}
              {skillSegments.map((segment, idx) => {
                const color = getSkillColor(segment.index, segment.quality, segment.prevQuality);
                const isSelected = selectedSkillIndex === segment.index;
                const isLastSegment = idx === skillSegments.length - 1;
                return (
                  <motion.div
                    key={segment.index}
                    className={`skill-segment absolute top-0 bottom-0 ${color.bg} ${color.opacity} ${
                      isReviewMode ? 'cursor-context-menu' : ''
                    } ${
                      !isLastSegment ? `border-r-2 ${color.border}` : ''
                    }`}
                    title={`${segment.displayName} (${segment.quality})${segment.isModified ? ' - Modified' : ''} ${isReviewMode ? '(Right-click to change quality)' : ''}`}
                    onContextMenu={(e) => handleSkillRightClick(e, segment.index)}
                    whileHover={isReviewMode ? {
                      opacity: 1,
                      transition: { duration: 0.2 }
                    } : {}}
                    animate={{
                      boxShadow: isSelected ? 'inset 0 0 0 2px rgba(0, 0, 0, 1)' : 'inset 0 0 0 0px rgba(0, 0, 0, 0)'
                    }}
                    transition={{ duration: 0.2 }}
                    style={{
                      left: `${segment.startPercent}%`,
                      width: `${segment.widthPercent}%`,
                      zIndex: isSelected ? 20 : 1
                    }}
                  >
                    {/* Show skill name if in review mode and segment is wide enough */}
                    {isReviewMode && segment.widthPercent > 8 && (
                      <motion.div
                        className="absolute inset-0 flex items-center justify-center"
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                        transition={{ delay: 0.1 }}
                      >
                        <span className="text-xs text-white font-medium truncate px-1 drop-shadow-md">
                          {segment.displayName}
                        </span>
                        {segment.isModified && (
                          <motion.span
                            className="absolute top-0.5 right-0.5 w-2 h-2 bg-white rounded-full"
                            initial={{ scale: 0 }}
                            animate={{ scale: 1 }}
                            transition={{ type: "spring", stiffness: 500, damping: 15 }}
                          />
                        )}
                      </motion.div>
                    )}
                  </motion.div>
                );
              })}

              {/* Hover preview in skill bar - show in both modes */}
              {hoverPercentage !== null && (
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-gray-400 opacity-60 pointer-events-none z-10"
                  style={{ left: `${hoverPercentage}%` }}
                />
              )}

              {/* Effective Range Overlay in Review Mode */}
              {isReviewMode && (
                <>
                  {/* Dimmed area before effective range */}
                  <div
                    className="absolute top-0 bottom-0 bg-black opacity-40"
                    style={{
                      left: 0,
                      width: `${(effectiveStartFrame / (totalFrames - 1)) * 100}%`
                    }}
                  />
                  {/* Dimmed area after effective range */}
                  <div
                    className="absolute top-0 bottom-0 bg-black opacity-40"
                    style={{
                      left: `${((effectiveEnd + 1) / (totalFrames - 1)) * 100}%`,
                      right: 0
                    }}
                  />
                </>
              )}
            </div>
          )}

          {/* Main Timeline track - Bottom (or only track if no skills) */}
          <div
            ref={sliderRef}
            className={`relative h-6 bg-white ${frameLabels?.skill ? 'rounded-b' : 'rounded'} border ${frameLabels?.skill ? 'border-t-0' : ''} border-gray-300 overflow-hidden shadow-inner ${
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

            {/* Hover preview - show in both modes */}
            {hoverPercentage !== null && (
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-gray-400 opacity-60 pointer-events-none"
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
          </div>

          {/* Playhead - positioned absolutely over both tracks */}
          <motion.div
            className={`absolute top-0 ${frameLabels?.skill ? (isReviewMode ? 'h-14' : 'h-10') : 'h-6'} bg-black cursor-pointer z-30`}
            style={{
              left: `${currentPercentage}%`,
              width: '1px'
            }}
            onMouseDown={handlePlayheadMouseDown}
            whileHover={{ scaleX: 1.5 }}
            animate={{
              boxShadow: isDraggingPlayhead
                ? '0 0 0 3px rgba(0, 0, 0, 0.2)'
                : '0 0 0 0px rgba(0, 0, 0, 0)'
            }}
          >
            {/* Playhead handle - small black triangle at top */}
            <div className="absolute -top-2 left-1/2 transform -translate-x-1/2">
              <div className="w-0 h-0 border-l-[4px] border-l-transparent border-r-[4px] border-r-transparent border-t-[6px] border-t-black" />
            </div>
            {/* Playhead handle - small black triangle at bottom */}
            <div className="absolute -bottom-2 left-1/2 transform -translate-x-1/2">
              <div className="w-0 h-0 border-l-[4px] border-l-transparent border-r-[4px] border-r-transparent border-b-[6px] border-b-black" />
            </div>
          </motion.div>

          {/* Range handles (review mode only) */}
          {isReviewMode && (
            <>
              {/* Start handle */}
              <motion.div
                className={`absolute top-0 ${frameLabels?.skill ? (isReviewMode ? 'h-14' : 'h-10') : 'h-6'} w-2 bg-green-500 cursor-ew-resize z-25`}
                style={{ left: `calc(${startPercentage}% - 4px)` }}
                onMouseDown={handleStartMouseDown}
                whileHover={{ scaleX: 1.5 }}
                animate={{
                  boxShadow: isDraggingStart
                    ? '0 0 0 4px rgba(34, 197, 94, 0.3)'
                    : '0 0 0 0px rgba(34, 197, 94, 0)'
                }}
              >
                <div className={`absolute -top-1 left-0 w-2 ${frameLabels?.skill ? 'h-12' : 'h-8'} bg-green-600 rounded-l-sm shadow-sm`}>
                  <div className="absolute inset-0 flex items-center justify-center">
                    <div className="w-0.5 h-4 bg-white opacity-70" />
                  </div>
                </div>
              </motion.div>

              {/* End handle */}
              <motion.div
                className={`absolute top-0 ${frameLabels?.skill ? (isReviewMode ? 'h-14' : 'h-10') : 'h-6'} w-2 bg-orange-500 cursor-ew-resize z-25`}
                style={{ left: `calc(${endPercentage}% - 4px)` }}
                onMouseDown={handleEndMouseDown}
                whileHover={{ scaleX: 1.5 }}
                animate={{
                  boxShadow: isDraggingEnd
                    ? '0 0 0 4px rgba(234, 88, 12, 0.3)'
                    : '0 0 0 0px rgba(234, 88, 12, 0)'
                }}
              >
                <div className={`absolute -top-1 left-0 w-2 ${frameLabels?.skill ? 'h-12' : 'h-8'} bg-orange-600 rounded-r-sm shadow-sm`}>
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

      {/* Right-Click Context Menu */}
      <AnimatePresence mode="wait">
        {selectedSkillIndex !== null && contextMenuPosition && skillSegments[selectedSkillIndex] && (
          <motion.div
            key={`context-menu-${selectedSkillIndex}`}
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.95 }}
            transition={{
              type: "spring",
              stiffness: 500,
              damping: 30,
              duration: 0.15
            }}
            className="context-menu fixed z-50 bg-white rounded-lg shadow-2xl border border-gray-200 overflow-hidden"
            style={{
              left: Math.min(contextMenuPosition.x, window.innerWidth - 200),
              top: (() => {
                // Menu height: header (~60px) + 5 items * ~40px = ~260px
                const menuHeight = 280;
                const bottomPadding = 20;
                const maxTop = window.innerHeight - menuHeight - bottomPadding;
                return Math.min(contextMenuPosition.y, maxTop);
              })()
            }}
          >
            {/* Header with skill name */}
            <div className="px-3 py-2 bg-gray-50 border-b border-gray-200">
              <div className="text-xs font-semibold text-gray-700">
                {skillSegments[selectedSkillIndex].displayName}
              </div>
              <div className="text-xs text-gray-500 mt-0.5">
                Current: {skillSegments[selectedSkillIndex].quality}
              </div>
            </div>

            {/* Quality options */}
            <div className="py-1">
              {[
                { quality: 'smooth' as EpisodeQuality, icon: CheckCircleIcon, label: 'Smooth', color: 'text-green-600', bgHover: 'hover:bg-green-50' },
                { quality: 'corrected' as EpisodeQuality, icon: WrenchIcon, label: 'Corrected', color: 'text-amber-600', bgHover: 'hover:bg-amber-50' },
                { quality: 'fail' as EpisodeQuality, icon: XCircleIcon, label: 'Failed', color: 'text-red-600', bgHover: 'hover:bg-red-50' },
                { quality: 'abort' as EpisodeQuality, icon: XMarkIcon, label: 'Aborted', color: 'text-purple-600', bgHover: 'hover:bg-purple-50' },
                { quality: 'N/A' as EpisodeQuality, icon: MinusCircleIcon, label: 'Unlabelled', color: 'text-gray-600', bgHover: 'hover:bg-gray-50' }
              ].map(({ quality, icon: Icon, label, color, bgHover }) => (
                <motion.button
                  key={quality}
                  onClick={() => handleQualitySelect(quality)}
                  className={`w-full px-3 py-2 flex items-center gap-2 text-left ${bgHover} transition-colors ${
                    skillSegments[selectedSkillIndex].quality === quality ? 'bg-gray-100' : ''
                  }`}
                  whileHover={{ x: 2 }}
                  whileTap={{ scale: 0.98 }}
                >
                  <Icon className={`w-4 h-4 ${color}`} />
                  <span className="text-sm text-gray-700">{label}</span>
                  {skillSegments[selectedSkillIndex].quality === quality && (
                    <motion.div
                      className="ml-auto w-2 h-2 bg-blue-500 rounded-full"
                      layoutId="selected-indicator"
                      transition={{ type: "spring", stiffness: 500, damping: 30 }}
                    />
                  )}
                </motion.button>
              ))}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
