'use client';

import { useState } from 'react';
import { motion } from 'framer-motion';
import { ChartBarIcon, TrophyIcon, CpuChipIcon, UserIcon, ChevronDownIcon, ChevronRightIcon } from '@heroicons/react/24/outline';

export interface PerformanceAnalysisData {
  models: {
    [modelName: string]: {
      episode_count: number;
      episode_quality: {
        [quality: string]: number;
      };
      skill_quality: {
        [quality: string]: number;
      };
      skill_quality_per_type?: {
        [skillName: string]: {
          [quality: string]: number;
        };
      };
      success_rate: number;
      skill_success_rate: number;
      skill_success_rates?: {
        [skillName: string]: number;
      };
      skills_performed: string[];
      unique_skills_count: number;
      average_episode_length: number;
      total_skills_executed: number;
    };
  };
  summary: {
    total_episodes: number;
    total_models: number;
    model_names: string[];
    best_performing_model: string | null;
    best_success_rate: number;
  };
  comparisons?: {
    [modelName: string]: {
      improvement_over_teleoperation: number;
      relative_improvement: number;
    };
  };
}

interface PerformanceAnalysisDisplayProps {
  data: PerformanceAnalysisData;
}

const qualityColors: { [key: string]: string } = {
  smooth: 'bg-green-500',
  corrected: 'bg-yellow-500',
  fail: 'bg-red-500',
  abort: 'bg-purple-500',
  'N/A': 'bg-gray-400',
};

const qualityTextColors: { [key: string]: string } = {
  smooth: 'text-green-700',
  corrected: 'text-yellow-700',
  fail: 'text-red-700',
  abort: 'text-purple-700',
  'N/A': 'text-gray-600',
};

export default function PerformanceAnalysisDisplay({ data }: PerformanceAnalysisDisplayProps) {
  // State for collapsible skill quality sections
  const [expandedSkills, setExpandedSkills] = useState<{ [modelName: string]: boolean }>({});

  // Sort models by success rate for display
  const sortedModels = Object.entries(data.models).sort(
    ([, a], [, b]) => b.success_rate - a.success_rate
  );

  const toggleSkillExpansion = (modelName: string) => {
    setExpandedSkills(prev => ({
      ...prev,
      [modelName]: !prev[modelName]
    }));
  };

  const getModelIcon = (modelName: string) => {
    return modelName === 'teleoperation' ? (
      <UserIcon className="w-5 h-5" />
    ) : (
      <CpuChipIcon className="w-5 h-5" />
    );
  };

  const formatPercentage = (value: number) => {
    return `${(value * 100).toFixed(1)}%`;
  };

  return (
    <div className="space-y-6 p-4">
      {/* Summary Section */}
      <div className="bg-blue-50 rounded-lg p-4 border border-blue-200">
        <div className="flex items-center gap-2 mb-3">
          <TrophyIcon className="w-5 h-5 text-blue-600" />
          <h3 className="font-semibold text-blue-900">Performance Summary</h3>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div>
            <p className="text-sm text-gray-600">Total Episodes</p>
            <p className="text-xl font-bold text-gray-900">{data.summary.total_episodes}</p>
          </div>
          <div>
            <p className="text-sm text-gray-600">Total Models</p>
            <p className="text-xl font-bold text-gray-900">{data.summary.total_models}</p>
          </div>
          <div>
            <p className="text-sm text-gray-600">Best Model</p>
            <p className="text-lg font-bold text-green-700 truncate">
              {data.summary.best_performing_model || 'N/A'}
            </p>
          </div>
          <div>
            <p className="text-sm text-gray-600">Best Success Rate</p>
            <p className="text-xl font-bold text-green-700">
              {formatPercentage(data.summary.best_success_rate)}
            </p>
          </div>
        </div>
      </div>

      {/* Model Performance Comparison */}
      <div className="space-y-4">
        <h3 className="font-semibold text-gray-900 flex items-center gap-2">
          <ChartBarIcon className="w-5 h-5" />
          Model Performance Comparison
        </h3>

        {sortedModels.map(([modelName, modelData], index) => (
          <motion.div
            key={modelName}
            initial={{ opacity: 0, x: -20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: index * 0.1 }}
            className="bg-white rounded-lg border border-gray-200 p-4"
          >
            {/* Model Header */}
            <div className="flex items-center justify-between mb-3">
              <div className="flex items-center gap-2">
                {getModelIcon(modelName)}
                <h4 className="font-medium text-gray-900">{modelName}</h4>
                <span className="text-sm text-gray-500">
                  ({modelData.episode_count} episodes)
                </span>
              </div>
              <div className="flex items-center gap-4">
                <div className="text-right">
                  <p className="text-xs text-gray-500">Episode Success</p>
                  <p className="text-lg font-bold text-green-600">
                    {formatPercentage(modelData.success_rate)}
                  </p>
                </div>
                <div className="text-right">
                  <p className="text-xs text-gray-500">Skill Success</p>
                  <p className="text-lg font-bold text-blue-600">
                    {formatPercentage(modelData.skill_success_rate)}
                  </p>
                </div>
              </div>
            </div>

            {/* Episode Quality Distribution */}
            <div className="mb-4">
              <p className="text-sm text-gray-600 mb-2">Episode Quality Distribution</p>
              <div className="flex gap-1 items-center">
                <div className="flex-1 bg-gray-100 rounded-full h-6 overflow-hidden flex">
                  {Object.entries(modelData.episode_quality).map(([quality, count]) => {
                    const percentage = (count / modelData.episode_count) * 100;
                    return (
                      <motion.div
                        key={quality}
                        initial={{ width: 0 }}
                        animate={{ width: `${percentage}%` }}
                        transition={{ duration: 0.5, delay: index * 0.1 }}
                        className={`${qualityColors[quality] || 'bg-gray-400'} relative group`}
                        title={`${quality}: ${count} (${percentage.toFixed(1)}%)`}
                      >
                        {percentage > 10 && (
                          <span className="absolute inset-0 flex items-center justify-center text-xs text-white font-medium">
                            {percentage.toFixed(0)}%
                          </span>
                        )}
                      </motion.div>
                    );
                  })}
                </div>
              </div>

              {/* Quality Legend */}
              <div className="flex flex-wrap gap-2 mt-2">
                {Object.entries(modelData.episode_quality).map(([quality, count]) => (
                  <div key={quality} className="flex items-center gap-1 text-xs">
                    <div className={`w-3 h-3 rounded ${qualityColors[quality]}`} />
                    <span className={qualityTextColors[quality]}>
                      {quality}: {count}
                    </span>
                  </div>
                ))}
              </div>
            </div>

            {/* Per-Skill Quality Distribution (collapsible) */}
            {modelData.skill_quality_per_type && Object.keys(modelData.skill_quality_per_type).length > 0 && (
              <div className="mb-4">
                <button
                  onClick={() => toggleSkillExpansion(modelName)}
                  className="flex items-center gap-2 text-sm text-gray-600 hover:text-gray-800 transition-colors mb-2"
                >
                  {expandedSkills[modelName] ? (
                    <ChevronDownIcon className="w-4 h-4" />
                  ) : (
                    <ChevronRightIcon className="w-4 h-4" />
                  )}
                  <span>
                    Skill Quality Distributions ({Object.keys(modelData.skill_quality_per_type).length} skills, {modelData.total_skills_executed} total executions)
                  </span>
                </button>

                {expandedSkills[modelName] && (
                  <motion.div
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: 'auto', opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    transition={{ duration: 0.3 }}
                    className="space-y-3 ml-6"
                  >
                    {Object.entries(modelData.skill_quality_per_type)
                      .sort(([a], [b]) => a.localeCompare(b))
                      .map(([skillName, qualities]) => {
                        const totalCount = Object.values(qualities).reduce((sum, count) => sum + count, 0);
                        const successRate = modelData.skill_success_rates?.[skillName] || 0;

                        return (
                          <div key={skillName} className="space-y-1">
                            <div className="flex items-center justify-between">
                              <p className="text-xs font-medium text-gray-700">
                                {skillName} <span className="text-gray-500">({totalCount} executions)</span>
                              </p>
                              <p className="text-xs font-medium text-green-600">
                                {(successRate * 100).toFixed(1)}% success
                              </p>
                            </div>
                            <div className="flex gap-1 items-center">
                              <div className="flex-1 bg-gray-100 rounded-full h-4 overflow-hidden flex">
                                {Object.entries(qualities).map(([quality, count]) => {
                                  const percentage = (count / totalCount) * 100;
                                  return (
                                    <motion.div
                                      key={quality}
                                      initial={{ width: 0 }}
                                      animate={{ width: `${percentage}%` }}
                                      transition={{ duration: 0.5 }}
                                      className={`${qualityColors[quality] || 'bg-gray-400'} relative`}
                                      title={`${quality}: ${count} (${percentage.toFixed(1)}%)`}
                                    >
                                      {percentage > 15 && (
                                        <span className="absolute inset-0 flex items-center justify-center text-[10px] text-white font-medium">
                                          {percentage.toFixed(0)}%
                                        </span>
                                      )}
                                    </motion.div>
                                  );
                                })}
                              </div>
                            </div>
                            {/* Mini legend for this skill */}
                            <div className="flex flex-wrap gap-1">
                              {Object.entries(qualities).map(([quality, count]) => (
                                <span key={quality} className={`text-[10px] ${qualityTextColors[quality]}`}>
                                  {quality}: {count}
                                </span>
                              ))}
                            </div>
                          </div>
                        );
                      })}
                  </motion.div>
                )}
              </div>
            )}

            {/* Overall Skill Quality Summary (if skills exist but no per-type data) */}
            {!modelData.skill_quality_per_type && modelData.total_skills_executed > 0 && (
              <div className="mb-4">
                <p className="text-sm text-gray-600 mb-2">
                  Overall Skill Quality ({modelData.total_skills_executed} total skills)
                </p>
                <div className="flex gap-1 items-center">
                  <div className="flex-1 bg-gray-100 rounded-full h-6 overflow-hidden flex">
                    {Object.entries(modelData.skill_quality).map(([quality, count]) => {
                      const percentage = (count / modelData.total_skills_executed) * 100;
                      return (
                        <motion.div
                          key={quality}
                          initial={{ width: 0 }}
                          animate={{ width: `${percentage}%` }}
                          transition={{ duration: 0.5, delay: index * 0.1 + 0.2 }}
                          className={`${qualityColors[quality] || 'bg-gray-400'} relative`}
                          title={`${quality}: ${count} (${percentage.toFixed(1)}%)`}
                        >
                          {percentage > 10 && (
                            <span className="absolute inset-0 flex items-center justify-center text-xs text-white font-medium">
                              {percentage.toFixed(0)}%
                            </span>
                          )}
                        </motion.div>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}

            {/* Additional Stats */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-sm">
              <div>
                <p className="text-gray-500">Avg Episode Length</p>
                <p className="font-medium">{modelData.average_episode_length} frames</p>
              </div>
              <div>
                <p className="text-gray-500">Unique Skills</p>
                <p className="font-medium">{modelData.unique_skills_count}</p>
              </div>
              {data.comparisons && data.comparisons[modelName] && (
                <>
                  <div>
                    <p className="text-gray-500">vs Teleoperation</p>
                    <p className={`font-medium ${
                      data.comparisons[modelName].improvement_over_teleoperation > 0
                        ? 'text-green-600'
                        : 'text-red-600'
                    }`}>
                      {data.comparisons[modelName].improvement_over_teleoperation > 0 ? '+' : ''}
                      {(data.comparisons[modelName].improvement_over_teleoperation * 100).toFixed(1)}%
                    </p>
                  </div>
                  <div>
                    <p className="text-gray-500">Relative Improvement</p>
                    <p className={`font-medium ${
                      data.comparisons[modelName].relative_improvement > 0
                        ? 'text-green-600'
                        : 'text-red-600'
                    }`}>
                      {data.comparisons[modelName].relative_improvement > 0 ? '+' : ''}
                      {data.comparisons[modelName].relative_improvement.toFixed(1)}%
                    </p>
                  </div>
                </>
              )}
            </div>

            {/* Skills Performed (collapsible for many skills) */}
            {modelData.skills_performed.length > 0 && (
              <details className="mt-3">
                <summary className="text-sm text-gray-600 cursor-pointer hover:text-gray-800">
                  Skills Performed ({modelData.skills_performed.length})
                </summary>
                <div className="mt-2 flex flex-wrap gap-1">
                  {modelData.skills_performed.map(skill => (
                    <span
                      key={skill}
                      className="px-2 py-1 bg-gray-100 text-gray-700 rounded text-xs"
                    >
                      {skill}
                    </span>
                  ))}
                </div>
              </details>
            )}
          </motion.div>
        ))}
      </div>

      {/* Comparison Insights */}
      {data.comparisons && Object.keys(data.comparisons).length > 0 && (
        <div className="bg-yellow-50 rounded-lg p-4 border border-yellow-200">
          <h3 className="font-semibold text-yellow-900 mb-2">Key Insights</h3>
          <ul className="space-y-1 text-sm text-yellow-800">
            {Object.entries(data.comparisons)
              .filter(([, comp]) => comp.improvement_over_teleoperation > 0)
              .sort(([, a], [, b]) => b.improvement_over_teleoperation - a.improvement_over_teleoperation)
              .slice(0, 3)
              .map(([model, comp]) => (
                <li key={model}>
                  • <span className="font-medium">{model}</span> performs{' '}
                  {comp.relative_improvement.toFixed(1)}% better than teleoperation
                </li>
              ))}
          </ul>
        </div>
      )}
    </div>
  );
}
