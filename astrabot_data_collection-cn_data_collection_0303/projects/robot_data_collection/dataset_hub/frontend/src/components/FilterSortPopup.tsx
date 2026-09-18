'use client';

import { useState, useEffect, useRef } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  FunnelIcon,
  ArrowsUpDownIcon,
  XMarkIcon,
  ChevronDownIcon
} from '@heroicons/react/24/outline';
import { EpisodeQuality } from '@/types/api';

interface FilterSortPopupProps {
  isOpen: boolean;
  onClose: () => void;
  onFilterChange: (filters: FilterOptions) => void;
  onSortChange: (sortType: SortType) => void;
  availableSkills: string[];
  availableModels: string[];
  isReviewMode: boolean;
  anchorRef?: React.RefObject<HTMLElement | null>;
}

export interface FilterOptions {
  qualities: EpisodeQuality[];
  skills: string[];
  models: string[];
  showReviewed: boolean | null; // null = all, true = only reviewed, false = only unreviewed
}

export type SortType = 'default' | 'random';

const qualityOptions: { value: EpisodeQuality; label: string; color: string }[] = [
  { value: 'smooth', label: 'Smooth', color: 'bg-green-100 text-green-700' },
  { value: 'corrected', label: 'Corrected', color: 'bg-yellow-100 text-yellow-700' },
  { value: 'fail', label: 'Failed', color: 'bg-red-100 text-red-700' },
  { value: 'abort', label: 'Aborted', color: 'bg-purple-100 text-purple-700' },
  { value: 'N/A', label: 'Unlabelled', color: 'bg-gray-100 text-gray-600' }
];

export default function FilterSortPopup({
  isOpen,
  onClose,
  onFilterChange,
  onSortChange,
  availableSkills,
  availableModels,
  isReviewMode,
  anchorRef
}: FilterSortPopupProps) {
  const [selectedQualities, setSelectedQualities] = useState<EpisodeQuality[]>([]);
  const [selectedSkills, setSelectedSkills] = useState<string[]>([]);
  const [selectedModels, setSelectedModels] = useState<string[]>([]);
  const [showReviewed, setShowReviewed] = useState<boolean | null>(null);
  const [sortType, setSortType] = useState<SortType>('default');
  const [qualityFilterExpanded, setQualityFilterExpanded] = useState(true);
  const [skillFilterExpanded, setSkillFilterExpanded] = useState(true);
  const [modelFilterExpanded, setModelFilterExpanded] = useState(true);
  const popupRef = useRef<HTMLDivElement>(null);

  // Apply filters whenever they change
  useEffect(() => {
    onFilterChange({
      qualities: selectedQualities,
      skills: selectedSkills,
      models: selectedModels,
      showReviewed
    });
  }, [selectedQualities, selectedSkills, selectedModels, showReviewed, onFilterChange]);

  // Apply sort whenever it changes
  useEffect(() => {
    onSortChange(sortType);
  }, [sortType, onSortChange]);

  // Handle click outside
  useEffect(() => {
    const handleClickOutside = (event: MouseEvent) => {
      if (isOpen &&
          popupRef.current &&
          !popupRef.current.contains(event.target as Node) &&
          anchorRef?.current &&
          !anchorRef.current.contains(event.target as Node)) {
        onClose();
      }
    };

    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, [isOpen, onClose, anchorRef]);

  const toggleQuality = (quality: EpisodeQuality) => {
    setSelectedQualities(prev =>
      prev.includes(quality)
        ? prev.filter(q => q !== quality)
        : [...prev, quality]
    );
  };

  const toggleSkill = (skill: string) => {
    setSelectedSkills(prev =>
      prev.includes(skill)
        ? prev.filter(s => s !== skill)
        : [...prev, skill]
    );
  };

  const toggleModel = (model: string) => {
    setSelectedModels(prev =>
      prev.includes(model)
        ? prev.filter(m => m !== model)
        : [...prev, model]
    );
  };

  const clearAllFilters = () => {
    setSelectedQualities([]);
    setSelectedSkills([]);
    setSelectedModels([]);
    setShowReviewed(null);
    setSortType('default');
  };

  const hasActiveFilters = selectedQualities.length > 0 || selectedSkills.length > 0 || selectedModels.length > 0 || showReviewed !== null || sortType !== 'default';

  // Calculate popup position
  const getPopupStyle = () => {
    if (anchorRef?.current) {
      const rect = anchorRef.current.getBoundingClientRect();
      return {
        position: 'fixed' as const,
        top: `${rect.bottom + 8}px`,
        left: `${rect.left}px`,
        zIndex: 50
      };
    }
    return {
      position: 'fixed' as const,
      top: '50%',
      left: '50%',
      transform: 'translate(-50%, -50%)',
      zIndex: 50
    };
  };

  return (
    <AnimatePresence>
      {isOpen && (
        <motion.div
          ref={popupRef}
          style={getPopupStyle()}
          initial={{ opacity: 0, scale: 0.95, y: -10 }}
          animate={{ opacity: 1, scale: 1, y: 0 }}
          exit={{ opacity: 0, scale: 0.95, y: -10 }}
          transition={{ duration: 0.2, ease: 'easeOut' }}
          className={`w-80 max-h-[600px] overflow-auto ${isReviewMode ? 'bg-orange-50 border-orange-200' : 'bg-white border-gray-200'} border rounded-lg shadow-xl`}
        >
          <div className="p-4 space-y-4">
            {/* Header */}
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.1 }}
              className="flex items-center justify-between border-b pb-3"
            >
              <h3 className="font-semibold text-gray-900 flex items-center gap-2">
                <FunnelIcon className="w-5 h-5 text-gray-600" />
                Filters & Sort
              </h3>
              <div className="flex items-center gap-2">
                {hasActiveFilters && (
                  <motion.button
                    whileHover={{ scale: 1.05 }}
                    whileTap={{ scale: 0.95 }}
                    onClick={clearAllFilters}
                    className="text-xs text-blue-600 hover:text-blue-800 transition-colors"
                  >
                    Clear all
                  </motion.button>
                )}
                <motion.button
                  whileHover={{ scale: 1.1, rotate: 90 }}
                  whileTap={{ scale: 0.9 }}
                  onClick={onClose}
                  className="text-gray-400 hover:text-gray-600 transition-colors"
                >
                  <XMarkIcon className="w-5 h-5" />
                </motion.button>
              </div>
            </motion.div>

            {/* Sort Options */}
            <motion.div
              initial={{ opacity: 0, x: -20 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: 0.15 }}
              className="space-y-2"
            >
              <div className="flex items-center gap-2">
                <ArrowsUpDownIcon className="w-4 h-4 text-gray-500" />
                <span className="text-sm font-medium text-gray-700">Sort Order</span>
              </div>
              <div className="space-y-1 ml-6">
                <motion.label
                  whileHover={{ x: 2 }}
                  className="flex items-center gap-2 cursor-pointer"
                >
                  <input
                    type="radio"
                    name="sort"
                    value="default"
                    checked={sortType === 'default'}
                    onChange={(e) => setSortType(e.target.value as SortType)}
                    className="text-blue-600"
                  />
                  <span className="text-sm text-gray-600">Default (by index)</span>
                </motion.label>
                <motion.label
                  whileHover={{ x: 2 }}
                  className="flex items-center gap-2 cursor-pointer"
                >
                  <input
                    type="radio"
                    name="sort"
                    value="random"
                    checked={sortType === 'random'}
                    onChange={(e) => setSortType(e.target.value as SortType)}
                    className="text-blue-600"
                  />
                  <span className="text-sm text-gray-600">Random (shuffle)</span>
                </motion.label>
              </div>
            </motion.div>

            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.2 }}
              className="border-t pt-4"
            >
              {/* Quality Filter */}
              <div className="space-y-2">
                <motion.button
                  whileHover={{ backgroundColor: 'rgba(0,0,0,0.02)' }}
                  onClick={() => setQualityFilterExpanded(!qualityFilterExpanded)}
                  className="flex items-center justify-between w-full text-left p-1 -m-1 rounded"
                >
                  <div className="flex items-center gap-2">
                    <motion.div
                      animate={{ rotate: qualityFilterExpanded ? 0 : -90 }}
                      transition={{ duration: 0.2 }}
                    >
                      <ChevronDownIcon className="w-4 h-4 text-gray-500" />
                    </motion.div>
                    <span className="text-sm font-medium text-gray-700">Quality</span>
                    <AnimatePresence>
                      {selectedQualities.length > 0 && (
                        <motion.span
                          initial={{ scale: 0 }}
                          animate={{ scale: 1 }}
                          exit={{ scale: 0 }}
                          className="text-xs bg-blue-100 text-blue-700 px-1.5 py-0.5 rounded-full"
                        >
                          {selectedQualities.length}
                        </motion.span>
                      )}
                    </AnimatePresence>
                  </div>
                </motion.button>

                <AnimatePresence>
                  {qualityFilterExpanded && (
                    <motion.div
                      initial={{ height: 0, opacity: 0 }}
                      animate={{ height: 'auto', opacity: 1 }}
                      exit={{ height: 0, opacity: 0 }}
                      transition={{ duration: 0.2 }}
                      className="overflow-hidden"
                    >
                      <div className="space-y-1 ml-6 py-1">
                        {qualityOptions.map((option, index) => (
                          <motion.label
                            key={option.value}
                            initial={{ opacity: 0, x: -10 }}
                            animate={{ opacity: 1, x: 0 }}
                            transition={{ delay: index * 0.05 }}
                            whileHover={{ x: 2 }}
                            className="flex items-center gap-2 cursor-pointer"
                          >
                            <input
                              type="checkbox"
                              checked={selectedQualities.includes(option.value)}
                              onChange={() => toggleQuality(option.value)}
                              className="rounded text-blue-600"
                            />
                            <span className={`text-xs px-2 py-0.5 rounded ${option.color}`}>
                              {option.label}
                            </span>
                          </motion.label>
                        ))}
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>

              {/* Skill Filter */}
              {availableSkills.length > 0 && (
                <div className="space-y-2 mt-4">
                  <motion.button
                    whileHover={{ backgroundColor: 'rgba(0,0,0,0.02)' }}
                    onClick={() => setSkillFilterExpanded(!skillFilterExpanded)}
                    className="flex items-center justify-between w-full text-left p-1 -m-1 rounded"
                  >
                    <div className="flex items-center gap-2">
                      <motion.div
                        animate={{ rotate: skillFilterExpanded ? 0 : -90 }}
                        transition={{ duration: 0.2 }}
                      >
                        <ChevronDownIcon className="w-4 h-4 text-gray-500" />
                      </motion.div>
                      <span className="text-sm font-medium text-gray-700">Skills</span>
                      <AnimatePresence>
                        {selectedSkills.length > 0 && (
                          <motion.span
                            initial={{ scale: 0 }}
                            animate={{ scale: 1 }}
                            exit={{ scale: 0 }}
                            className="text-xs bg-blue-100 text-blue-700 px-1.5 py-0.5 rounded-full"
                          >
                            {selectedSkills.length}
                          </motion.span>
                        )}
                      </AnimatePresence>
                    </div>
                  </motion.button>

                  <AnimatePresence>
                    {skillFilterExpanded && (
                      <motion.div
                        initial={{ height: 0, opacity: 0 }}
                        animate={{ height: 'auto', opacity: 1 }}
                        exit={{ height: 0, opacity: 0 }}
                        transition={{ duration: 0.2 }}
                        className="overflow-hidden"
                      >
                        <div className="space-y-1 ml-6 max-h-48 overflow-y-auto py-1">
                          {availableSkills.map((skill, index) => (
                            <motion.label
                              key={skill}
                              initial={{ opacity: 0, x: -10 }}
                              animate={{ opacity: 1, x: 0 }}
                              transition={{ delay: Math.min(index * 0.03, 0.3) }}
                              whileHover={{ x: 2 }}
                              className="flex items-center gap-2 cursor-pointer"
                            >
                              <input
                                type="checkbox"
                                checked={selectedSkills.includes(skill)}
                                onChange={() => toggleSkill(skill)}
                                className="rounded text-blue-600"
                              />
                              <span className="text-xs text-gray-600 truncate" title={skill}>
                                {skill}
                              </span>
                            </motion.label>
                          ))}
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
              )}

              {/* Model Filter */}
              {availableModels.length > 0 && (
                <div className="space-y-2 mt-4">
                  <motion.button
                    whileHover={{ backgroundColor: 'rgba(0,0,0,0.02)' }}
                    onClick={() => setModelFilterExpanded(!modelFilterExpanded)}
                    className="flex items-center justify-between w-full text-left p-1 -m-1 rounded"
                  >
                    <div className="flex items-center gap-2">
                      <motion.div
                        animate={{ rotate: modelFilterExpanded ? 0 : -90 }}
                        transition={{ duration: 0.2 }}
                      >
                        <ChevronDownIcon className="w-4 h-4 text-gray-500" />
                      </motion.div>
                      <span className="text-sm font-medium text-gray-700">Models</span>
                      <AnimatePresence>
                        {selectedModels.length > 0 && (
                          <motion.span
                            initial={{ scale: 0 }}
                            animate={{ scale: 1 }}
                            exit={{ scale: 0 }}
                            className="text-xs bg-blue-100 text-blue-700 px-1.5 py-0.5 rounded-full"
                          >
                            {selectedModels.length}
                          </motion.span>
                        )}
                      </AnimatePresence>
                    </div>
                  </motion.button>

                  <AnimatePresence>
                    {modelFilterExpanded && (
                      <motion.div
                        initial={{ height: 0, opacity: 0 }}
                        animate={{ height: 'auto', opacity: 1 }}
                        exit={{ height: 0, opacity: 0 }}
                        transition={{ duration: 0.2 }}
                        className="overflow-hidden"
                      >
                        <div className="space-y-1 ml-6 max-h-48 overflow-y-auto py-1">
                          {availableModels.map((model, index) => (
                            <motion.label
                              key={model}
                              initial={{ opacity: 0, x: -10 }}
                              animate={{ opacity: 1, x: 0 }}
                              transition={{ delay: Math.min(index * 0.03, 0.3) }}
                              whileHover={{ x: 2 }}
                              className="flex items-center gap-2 cursor-pointer"
                            >
                              <input
                                type="checkbox"
                                checked={selectedModels.includes(model)}
                                onChange={() => toggleModel(model)}
                                className="rounded text-blue-600"
                              />
                              <span className="text-xs text-gray-600 truncate" title={model}>
                                {model || 'Unspecified'}
                              </span>
                            </motion.label>
                          ))}
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
              )}

              {/* Review Status Filter */}
              <div className="space-y-2 mt-4">
                <div className="flex items-center gap-2">
                  <span className="text-sm font-medium text-gray-700">Review Status</span>
                </div>
                <div className="space-y-1 ml-2">
                  <motion.label
                    whileHover={{ x: 2 }}
                    className="flex items-center gap-2 cursor-pointer"
                  >
                    <input
                      type="radio"
                      name="reviewed"
                      checked={showReviewed === null}
                      onChange={() => setShowReviewed(null)}
                      className="text-blue-600"
                    />
                    <span className="text-sm text-gray-600">All</span>
                  </motion.label>
                  <motion.label
                    whileHover={{ x: 2 }}
                    className="flex items-center gap-2 cursor-pointer"
                  >
                    <input
                      type="radio"
                      name="reviewed"
                      checked={showReviewed === true}
                      onChange={() => setShowReviewed(true)}
                      className="text-blue-600"
                    />
                    <span className="text-sm text-gray-600">Reviewed only</span>
                  </motion.label>
                  <motion.label
                    whileHover={{ x: 2 }}
                    className="flex items-center gap-2 cursor-pointer"
                  >
                    <input
                      type="radio"
                      name="reviewed"
                      checked={showReviewed === false}
                      onChange={() => setShowReviewed(false)}
                      className="text-blue-600"
                    />
                    <span className="text-sm text-gray-600">Unreviewed only</span>
                  </motion.label>
                </div>
              </div>
            </motion.div>

            {/* Active Filters Summary */}
            <AnimatePresence>
              {hasActiveFilters && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  className="border-t pt-3 space-y-2 overflow-hidden"
                >
                  <div className="text-xs text-gray-500">Active filters:</div>
                  <div className="flex flex-wrap gap-1">
                    {selectedQualities.map(quality => (
                      <motion.span
                        key={quality}
                        initial={{ scale: 0 }}
                        animate={{ scale: 1 }}
                        exit={{ scale: 0 }}
                        whileHover={{ scale: 1.05 }}
                        className="inline-flex items-center gap-1 px-2 py-0.5 bg-blue-100 text-blue-700 rounded text-xs"
                      >
                        {quality}
                        <motion.button
                          whileHover={{ scale: 1.2 }}
                          whileTap={{ scale: 0.9 }}
                          onClick={() => toggleQuality(quality)}
                        >
                          <XMarkIcon className="w-3 h-3" />
                        </motion.button>
                      </motion.span>
                    ))}
                    {selectedSkills.map(skill => (
                      <motion.span
                        key={skill}
                        initial={{ scale: 0 }}
                        animate={{ scale: 1 }}
                        exit={{ scale: 0 }}
                        whileHover={{ scale: 1.05 }}
                        className="inline-flex items-center gap-1 px-2 py-0.5 bg-blue-100 text-blue-700 rounded text-xs"
                      >
                        {skill.length > 15 ? `${skill.substring(0, 15)}...` : skill}
                        <motion.button
                          whileHover={{ scale: 1.2 }}
                          whileTap={{ scale: 0.9 }}
                          onClick={() => toggleSkill(skill)}
                        >
                          <XMarkIcon className="w-3 h-3" />
                        </motion.button>
                      </motion.span>
                    ))}
                    {selectedModels.map(model => (
                      <motion.span
                        key={model}
                        initial={{ scale: 0 }}
                        animate={{ scale: 1 }}
                        exit={{ scale: 0 }}
                        whileHover={{ scale: 1.05 }}
                        className="inline-flex items-center gap-1 px-2 py-0.5 bg-purple-100 text-purple-700 rounded text-xs"
                      >
                        {(model || 'Unspecified').length > 20 ? `${(model || 'Unspecified').substring(0, 20)}...` : (model || 'Unspecified')}
                        <motion.button
                          whileHover={{ scale: 1.2 }}
                          whileTap={{ scale: 0.9 }}
                          onClick={() => toggleModel(model)}
                        >
                          <XMarkIcon className="w-3 h-3" />
                        </motion.button>
                      </motion.span>
                    ))}
                    {showReviewed !== null && (
                      <motion.span
                        initial={{ scale: 0 }}
                        animate={{ scale: 1 }}
                        exit={{ scale: 0 }}
                        whileHover={{ scale: 1.05 }}
                        className="inline-flex items-center gap-1 px-2 py-0.5 bg-green-100 text-green-700 rounded text-xs"
                      >
                        {showReviewed ? 'Reviewed' : 'Unreviewed'}
                        <motion.button
                          whileHover={{ scale: 1.2 }}
                          whileTap={{ scale: 0.9 }}
                          onClick={() => setShowReviewed(null)}
                        >
                          <XMarkIcon className="w-3 h-3" />
                        </motion.button>
                      </motion.span>
                    )}
                    {sortType === 'random' && (
                      <motion.span
                        initial={{ scale: 0 }}
                        animate={{ scale: 1 }}
                        exit={{ scale: 0 }}
                        whileHover={{ scale: 1.05 }}
                        className="inline-flex items-center gap-1 px-2 py-0.5 bg-gray-100 text-gray-700 rounded text-xs"
                      >
                        Random sort
                        <motion.button
                          whileHover={{ scale: 1.2 }}
                          whileTap={{ scale: 0.9 }}
                          onClick={() => setSortType('default')}
                        >
                          <XMarkIcon className="w-3 h-3" />
                        </motion.button>
                      </motion.span>
                    )}
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
