'use client';

import { useMemo, useCallback } from 'react';
import { motion } from 'framer-motion';
import { FrameLabel } from '@/types/api';

interface SkillSequenceVisualizationProps {
  frameLabels: FrameLabel | null;
  currentFrame: number;
  totalFrames: number;
  isReviewMode?: boolean;
  effectiveStartFrame?: number;
  effectiveEndFrame?: number;
  onHoverFrameChange?: (frame: number | null) => void;
  hoverFrame?: number | null;
}

// Color palette for skills - using distinct colors based on skill index and quality
const getSkillColor = (skillIndex: number, quality: string): { bg: string; border: string } => {
  // Define a palette of distinct colors
  const colorPalette = [
    { bg: 'bg-blue-500', border: 'border-blue-600' },
    { bg: 'bg-purple-500', border: 'border-purple-600' },
    { bg: 'bg-indigo-500', border: 'border-indigo-600' },
    { bg: 'bg-teal-500', border: 'border-teal-600' },
    { bg: 'bg-orange-500', border: 'border-orange-600' },
    { bg: 'bg-pink-500', border: 'border-pink-600' },
    { bg: 'bg-cyan-500', border: 'border-cyan-600' },
    { bg: 'bg-lime-500', border: 'border-lime-600' },
  ];

  // Get base color from palette
  const baseColor = colorPalette[skillIndex % colorPalette.length];

  // Modify opacity/intensity based on quality
  const qualityModifier = {
    smooth: { bg: baseColor.bg, border: baseColor.border },
    fail: { bg: 'bg-red-500', border: 'border-red-600' },
    corrected: { bg: 'bg-amber-500', border: 'border-amber-600' },
    abort: { bg: 'bg-purple-500', border: 'border-purple-600' },
    'N/A': { bg: 'bg-gray-500', border: 'border-gray-600' }
  };

  // For specific qualities, use their designated colors; otherwise use palette color
  if (quality === 'fail' || quality === 'corrected' || quality === 'abort' || quality === 'N/A') {
    return qualityModifier[quality as keyof typeof qualityModifier];
  }

  return baseColor;
};

// Get skill display name (last part after the last dot)
const getSkillDisplayName = (skillName: string): string => {
  const parts = skillName.split('.');
  const lastPart = parts[parts.length - 1];
  // Remove hash suffix if present
  return lastPart.split('_').slice(0, -1).join('_') || lastPart;
};

export default function SkillSequenceVisualization({
  frameLabels,
  currentFrame,
  totalFrames,
  isReviewMode = false,
  effectiveStartFrame = 0,
  effectiveEndFrame,
  onHoverFrameChange,
  hoverFrame
}: SkillSequenceVisualizationProps) {
  const effectiveEnd = effectiveEndFrame ?? totalFrames - 1;

  // Calculate skill segments based on breakpoints
  const skillSegments = useMemo(() => {
    if (!frameLabels?.skill) return [];

    const { skill_sequence, skill_quality, breakpoints } = frameLabels.skill;
    const segments = [];
    let startFrame = 0;

    for (let i = 0; i < skill_sequence.length; i++) {
      const endFrame = i < breakpoints.length ? breakpoints[i] : totalFrames - 1;
      const quality = skill_quality[i] || 'N/A';

      segments.push({
        skillName: skill_sequence[i],
        displayName: getSkillDisplayName(skill_sequence[i]),
        quality,
        startFrame,
        endFrame,
        startPercent: (startFrame / (totalFrames - 1)) * 100,
        widthPercent: ((endFrame - startFrame) / (totalFrames - 1)) * 100,
        index: i
      });

      startFrame = endFrame;
    }

    return segments;
  }, [frameLabels, totalFrames]);

  // Find current skill
  const currentSkill = useMemo(() => {
    const actualFrame = isReviewMode ? currentFrame : effectiveStartFrame + currentFrame;
    return skillSegments.find(seg =>
      actualFrame >= seg.startFrame && actualFrame < seg.endFrame
    );
  }, [currentFrame, skillSegments, isReviewMode, effectiveStartFrame]);

  // Handle mouse interactions
  const handleMouseMove = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    if (!onHoverFrameChange) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const percentage = Math.max(0, Math.min(1, x / rect.width));
    const frame = Math.floor(percentage * (totalFrames - 1));
    onHoverFrameChange(frame);
  }, [totalFrames, onHoverFrameChange]);

  const handleMouseLeave = useCallback(() => {
    if (onHoverFrameChange) {
      onHoverFrameChange(null);
    }
  }, [onHoverFrameChange]);

  if (!frameLabels?.skill || skillSegments.length === 0) {
    return null;
  }

  return (
    <div className="flex items-center gap-3">
      {/* Left side: Current skill indicator - matching timeline's frame counter width */}
      <div className="text-sm text-gray-600 whitespace-nowrap min-w-0" style={{ width: '88px' }}>
        {currentSkill ? (
          <div className="flex flex-col gap-0.5">
            <span className={`px-2 py-0.5 rounded text-white font-medium text-xs ${getSkillColor(currentSkill.index, currentSkill.quality).bg}`}>
              {currentSkill.displayName}
            </span>
            <span className={`text-xs ${
              currentSkill.quality === 'smooth' ? 'text-green-600' :
              currentSkill.quality === 'fail' ? 'text-red-600' :
              currentSkill.quality === 'corrected' ? 'text-amber-600' :
              currentSkill.quality === 'abort' ? 'text-purple-600' :
              'text-gray-600'
            }`}>
              {currentSkill.quality}
            </span>
          </div>
        ) : (
          <div className="text-xs text-gray-400">No skill</div>
        )}
      </div>

      {/* Center: Skill Timeline Bar - matching timeline's track container */}
      <div className="flex-1 relative py-2">
        <div
          className="relative h-6 bg-white rounded border border-gray-300 overflow-hidden shadow-inner"
          onMouseMove={handleMouseMove}
          onMouseLeave={handleMouseLeave}
        >
        {/* Skill Segments */}
        {skillSegments.map((segment) => {
          const color = getSkillColor(segment.index, segment.quality);
          return (
            <div
              key={segment.index}
              className={`absolute top-0 bottom-0 ${color.bg} opacity-80 border-r-2 ${color.border}`}
              style={{
                left: `${segment.startPercent}%`,
                width: `${segment.widthPercent}%`
              }}
              title={`${segment.displayName} (${segment.quality})`}
            >
              {/* Skill name label if segment is wide enough */}
              {segment.widthPercent > 10 && (
                <div className="absolute inset-0 flex items-center justify-center">
                  <span className="text-xs text-white font-medium truncate px-1 drop-shadow-md">
                    {segment.displayName}
                  </span>
                </div>
              )}
            </div>
          );
        })}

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

        {/* Hover preview - matching timeline */}
        {hoverFrame !== null && hoverFrame !== undefined && !isReviewMode && (
          <div
            className="absolute top-0 bottom-0 w-0.5 bg-blue-400 opacity-80 pointer-events-none z-20"
            style={{ left: `${(hoverFrame / (totalFrames - 1)) * 100}%` }}
          />
        )}

        {/* Current Frame Indicator - matching timeline playhead style */}
        <motion.div
          className="absolute top-0 bottom-0 w-0.5 bg-red-500 z-10"
          style={{
            left: `${((isReviewMode ? currentFrame : effectiveStartFrame + currentFrame) / (totalFrames - 1)) * 100}%`
          }}
          animate={{
            boxShadow: '0 0 0 2px rgba(239, 68, 68, 0.3)'
          }}
        >
          {/* Matching playhead handle style */}
          <div className="absolute -top-1 -left-1.5 w-3 h-8 bg-red-500 rounded-sm shadow-sm pointer-events-none">
            <div className="absolute inset-x-0 top-0 h-2 bg-red-600 rounded-t-sm" />
          </div>
        </motion.div>
        </div>
      </div>

      {/* Right side: Skill info - matching timeline's frame info width */}
      <div className="text-xs text-gray-500 whitespace-nowrap min-w-0" style={{ width: '60px' }}>
        <div className="text-right font-mono">
          <div>Skills: {skillSegments.length}</div>
        </div>
      </div>
    </div>
  );
}
