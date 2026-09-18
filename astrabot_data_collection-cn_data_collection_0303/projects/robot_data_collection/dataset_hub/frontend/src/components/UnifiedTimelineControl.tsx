'use client';

import { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import IntegratedTimeline from './IntegratedTimeline';
import {
  PlayIcon,
  PauseIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  ChevronUpIcon,
  ChevronDownIcon
} from '@heroicons/react/24/outline';
import { FrameLabel, EpisodeQuality } from '@/types/api';

interface UnifiedTimelineControlProps {
  // Playback props
  currentFrame: number;
  totalFrames: number;
  effectiveFrameCount: number;
  isPlaying: boolean;
  playbackRate: number;
  onPlayPause: () => void;
  onFrameChange: (frame: number) => void;
  onNextFrame: () => void;
  onPreviousFrame: () => void;
  onPlaybackRateChange: (rate: number) => void;

  // Timeline props
  startFrame: number;
  endFrame: number;
  effectiveStartFrame: number;
  effectiveEndFrame: number;
  onRangeChange: (start: number, end: number) => void;

  // Review mode props
  isReviewMode: boolean;
  episodeId: string;

  // Skill visualization props
  frameLabels?: FrameLabel | null;
  onSkillQualityChange?: (skillIndex: number, quality: EpisodeQuality) => void;
  modifiedSkillQualities?: Record<number, EpisodeQuality>;

  // Segment props
  segments?: Record<string, Array<[number, number]>> | null;
  onSegmentsChange: (segments: Record<string, Array<[number, number]>>) => void;
}

export default function UnifiedTimelineControl({
  currentFrame,
  totalFrames,
  effectiveFrameCount,
  isPlaying,
  playbackRate,
  onPlayPause,
  onFrameChange,
  onNextFrame,
  onPreviousFrame,
  onPlaybackRateChange,
  startFrame,
  endFrame,
  effectiveStartFrame,
  effectiveEndFrame,
  onRangeChange,
  isReviewMode,
  episodeId,
  frameLabels,
  onSkillQualityChange,
  modifiedSkillQualities,
  segments,
  onSegmentsChange
}: UnifiedTimelineControlProps) {
  const [isExpanded, setIsExpanded] = useState(false);
  const [showSpeedMenu, setShowSpeedMenu] = useState(false);

  // Playback speed options
  const speedOptions = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3];

  return (
    <div className="bg-gray-50 border-t border-gray-200">
      {/* Control Bar - Always visible */}
      <div className="px-3 py-2 border-b border-gray-200">
        <div className="flex items-center justify-between">
          {/* Left: Playback Controls */}
          <div className="flex items-center gap-2">
            <button
              onClick={onPreviousFrame}
              disabled={currentFrame === 0}
              className="p-1.5 rounded hover:bg-gray-200 disabled:opacity-50 transition-colors"
              title="Previous Frame"
            >
              <ChevronLeftIcon className="w-4 h-4" />
            </button>

            <button
              onClick={onPlayPause}
              className="p-1.5 rounded hover:bg-gray-200 transition-colors"
              title={isPlaying ? "Pause" : "Play"}
            >
              {isPlaying ? (
                <PauseIcon className="w-5 h-5" />
              ) : (
                <PlayIcon className="w-5 h-5" />
              )}
            </button>

            <button
              onClick={onNextFrame}
              disabled={currentFrame >= effectiveFrameCount - 1}
              className="p-1.5 rounded hover:bg-gray-200 disabled:opacity-50 transition-colors"
              title="Next Frame"
            >
              <ChevronRightIcon className="w-4 h-4" />
            </button>

            {/* Speed Control */}
            <div className="relative ml-2">
              <button
                onClick={() => setShowSpeedMenu(!showSpeedMenu)}
                className="px-2 py-1 text-xs bg-white border border-gray-300 rounded hover:bg-gray-50 transition-colors"
              >
                {playbackRate}x
              </button>

              <AnimatePresence>
                {showSpeedMenu && (
                  <motion.div
                    initial={{ opacity: 0, y: -10 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -10 }}
                    className="absolute bottom-full left-0 mb-1 bg-white border border-gray-200 rounded-md shadow-lg z-50"
                  >
                    {speedOptions.map(speed => (
                      <button
                        key={speed}
                        onClick={() => {
                          onPlaybackRateChange(speed);
                          setShowSpeedMenu(false);
                        }}
                        className={`block w-full px-3 py-1.5 text-xs text-left hover:bg-gray-100 ${
                          playbackRate === speed ? 'bg-blue-50 text-blue-600' : ''
                        }`}
                      >
                        {speed}x
                      </button>
                    ))}
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </div>

          {/* Center: Frame Info */}
          <div className="flex items-center gap-4 text-sm">
            <div className="text-gray-600">
              Frame: <span className="font-medium text-gray-900">
                {currentFrame} / {effectiveFrameCount - 1}
              </span>
            </div>

            {frameLabels?.skill && (
              <div className="text-gray-600">
                Skill: <span className="font-medium text-gray-900">
                  {(() => {
                    // currentFrame is always relative, convert to absolute for skill lookup
                    const actualFrame = effectiveStartFrame + currentFrame;
                    const skillIndex = frameLabels.skill.breakpoints.findIndex(bp => actualFrame < bp);
                    const currentSkillIndex = skillIndex === -1 ? frameLabels.skill.skill_sequence.length - 1 : skillIndex;
                    const skillName = frameLabels.skill.skill_sequence[currentSkillIndex];
                    return skillName ? skillName.split('.').pop()?.split('_').slice(0, -1).join('_') || skillName : 'N/A';
                  })()}
                </span>
              </div>
            )}
          </div>

          {/* Right: Expand/Collapse */}
          <button
            onClick={() => setIsExpanded(!isExpanded)}
            className="flex items-center gap-1 px-2 py-1 text-xs bg-gray-100 rounded hover:bg-gray-200 transition-colors"
          >
            {isExpanded ? (
              <>
                <ChevronUpIcon className="w-3 h-3" />
                Collapse
              </>
            ) : (
              <>
                <ChevronDownIcon className="w-3 h-3" />
                Expand Tracks
              </>
            )}
          </button>
        </div>
      </div>

      {/* Integrated Timeline */}
      <div className="py-2 overflow-hidden">
        <IntegratedTimeline
          currentFrame={currentFrame}
          totalFrames={totalFrames}
          effectiveStartFrame={isReviewMode ? 0 : effectiveStartFrame}
          effectiveEndFrame={isReviewMode ? totalFrames - 1 : effectiveEndFrame}
          effectiveFrameCount={effectiveFrameCount}
          onFrameChange={onFrameChange}
          isReviewMode={isReviewMode}
          startFrame={startFrame}
          endFrame={endFrame}
          onRangeChange={onRangeChange}
          frameLabels={frameLabels}
          onSkillQualityChange={onSkillQualityChange}
          modifiedSkillQualities={modifiedSkillQualities}
          segments={segments}
          onSegmentsChange={onSegmentsChange}
          isExpanded={isExpanded}
        />
      </div>
    </div>
  );
}
