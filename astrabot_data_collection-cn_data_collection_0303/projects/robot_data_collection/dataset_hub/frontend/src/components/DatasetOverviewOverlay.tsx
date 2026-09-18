'use client';

import { useState } from 'react';
import { DatasetInfo } from '@/types/api';
import { XMarkIcon, ChevronDownIcon, ChevronRightIcon } from '@heroicons/react/24/outline';
import DatasetIcon from '@/components/icons/DatasetIcon';
import { motion, AnimatePresence } from 'framer-motion';

interface DatasetOverviewOverlayProps {
  isOpen: boolean;
  onClose: () => void;
  datasetInfo: DatasetInfo;
  datasetPath: string;
}

export default function DatasetOverviewOverlay({
  isOpen,
  onClose,
  datasetInfo,
  datasetPath
}: DatasetOverviewOverlayProps) {
  const infoMetaObj = datasetInfo.info_meta_obj;
  const infoMeta = datasetInfo.info_meta;

  // State for collapsible sections - collapsed by default
  const [featuresExpanded, setFeaturesExpanded] = useState(false);
  const [skillsExpanded, setSkillsExpanded] = useState(false);

  return (
    <AnimatePresence>
      {isOpen && (
        <>
          {/* Backdrop with blur effect */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="fixed inset-0 bg-black/30 backdrop-blur-sm z-50"
            onClick={onClose}
          />

          {/* Modal */}
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.95 }}
            transition={{ duration: 0.2 }}
            className="fixed inset-0 flex items-center justify-center z-50 pointer-events-none"
          >
            <div className="bg-white rounded-lg shadow-xl w-[80%] max-h-[85vh] m-4 flex flex-col pointer-events-auto">
              {/* Fixed Header */}
              <div className="flex items-center justify-between p-6 border-b border-gray-200 flex-shrink-0">
                <div className="flex items-center gap-3">
                  <DatasetIcon size={24} />
                  <h2 className="text-xl font-bold text-gray-900">Dataset Overview</h2>
                </div>
                <button
                  onClick={onClose}
                  className="p-2 hover:bg-gray-100 rounded-lg transition-colors"
                >
                  <XMarkIcon className="w-5 h-5 text-gray-500" />
                </button>
              </div>

              {/* Scrollable Content */}
              <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {/* Dataset Path */}
          <div>
            <h3 className="text-lg font-semibold text-gray-900 mb-2">Dataset Path</h3>
            <div className="bg-gray-50 rounded p-3 font-mono text-sm">
              {datasetPath}
            </div>
          </div>

          {/* Basic Information */}
          <div>
            <h3 className="text-lg font-semibold text-gray-900 mb-3">Basic Information</h3>
            <div className="grid grid-cols-2 gap-4">
              <div className="bg-gray-50 rounded p-4">
                <div className="text-sm text-gray-500 mb-1">Total Episodes</div>
                <div className="text-2xl font-bold text-gray-900">
                  {infoMetaObj?.total_episodes || infoMeta?.total_episodes || 0}
                </div>
              </div>
              {infoMetaObj?.total_frames && (
                <div className="bg-gray-50 rounded p-4">
                  <div className="text-sm text-gray-500 mb-1">Total Frames</div>
                  <div className="text-2xl font-bold text-gray-900">
                    {infoMetaObj.total_frames.toLocaleString()}
                  </div>
                </div>
              )}
              {infoMetaObj?.total_tasks && (
                <div className="bg-gray-50 rounded p-4">
                  <div className="text-sm text-gray-500 mb-1">Total Tasks</div>
                  <div className="text-2xl font-bold text-gray-900">
                    {infoMetaObj.total_tasks}
                  </div>
                </div>
              )}
              {infoMetaObj?.total_videos && (
                <div className="bg-gray-50 rounded p-4">
                  <div className="text-sm text-gray-500 mb-1">Total Videos</div>
                  <div className="text-2xl font-bold text-gray-900">
                    {infoMetaObj.total_videos}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Technical Details */}
          {infoMetaObj && (
            <div>
              <h3 className="text-lg font-semibold text-gray-900 mb-3">Technical Details</h3>
              <div className="space-y-3">
                <div className="flex justify-between items-center py-2 border-b border-gray-100">
                  <span className="text-gray-600">Robot Type</span>
                  <span className="font-medium">{infoMetaObj.robot_type}</span>
                </div>
                <div className="flex justify-between items-center py-2 border-b border-gray-100">
                  <span className="text-gray-600">Codebase Version</span>
                  <span className="font-medium font-mono text-sm">{infoMetaObj.codebase_version}</span>
                </div>
                <div className="flex justify-between items-center py-2 border-b border-gray-100">
                  <span className="text-gray-600">Data Path</span>
                  <span className="font-medium font-mono text-sm">{infoMetaObj.data_path}</span>
                </div>
                <div className="flex justify-between items-center py-2 border-b border-gray-100">
                  <span className="text-gray-600">Video Path</span>
                  <span className="font-medium font-mono text-sm">{infoMetaObj.video_path}</span>
                </div>
              </div>
            </div>
          )}

          {/* Features - Collapsible */}
          {infoMetaObj?.features && Object.keys(infoMetaObj.features).length > 0 && (
            <div>
              <button
                onClick={() => setFeaturesExpanded(!featuresExpanded)}
                className="flex items-center justify-between w-full text-left mb-3 group"
              >
                <h3 className="text-lg font-semibold text-gray-900">
                  Dataset Features ({Object.keys(infoMetaObj.features).length})
                </h3>
                <div className="p-1 rounded hover:bg-gray-100 transition-colors">
                  {featuresExpanded ? (
                    <ChevronDownIcon className="w-5 h-5 text-gray-600" />
                  ) : (
                    <ChevronRightIcon className="w-5 h-5 text-gray-600" />
                  )}
                </div>
              </button>

              <AnimatePresence>
                {featuresExpanded && (
                  <motion.div
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: 'auto', opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    transition={{ duration: 0.2 }}
                    className="overflow-hidden"
                  >
                    <div className="space-y-2">
                      {Object.entries(infoMetaObj.features).map(([featureName, featureMeta]) => (
                        <div key={featureName} className="bg-gray-50 rounded p-3">
                          <div className="flex justify-between items-start">
                            <div>
                              <div className="font-medium text-gray-900">{featureName}</div>
                              <div className="text-sm text-gray-600">
                                Type: <span className="font-mono">{featureMeta.dtype}</span>
                              </div>
                              <div className="text-sm text-gray-600">
                                Shape: <span className="font-mono">[{featureMeta.shape.join(', ')}]</span>
                              </div>
                              {featureMeta.names && (
                                <div className="text-sm text-gray-600 mt-1">
                                  Names: <span className="font-mono">[{featureMeta.names.join(', ')}]</span>
                                </div>
                              )}
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          )}

          {/* Skills Information - Collapsible */}
          {datasetInfo.skill_meta && Object.keys(datasetInfo.skill_meta).length > 0 && (
            <div>
              <button
                onClick={() => setSkillsExpanded(!skillsExpanded)}
                className="flex items-center justify-between w-full text-left mb-3 group"
              >
                <h3 className="text-lg font-semibold text-gray-900">
                  Skills Information ({Object.keys(datasetInfo.skill_meta).length})
                </h3>
                <div className="p-1 rounded hover:bg-gray-100 transition-colors">
                  {skillsExpanded ? (
                    <ChevronDownIcon className="w-5 h-5 text-gray-600" />
                  ) : (
                    <ChevronRightIcon className="w-5 h-5 text-gray-600" />
                  )}
                </div>
              </button>

              <AnimatePresence>
                {skillsExpanded && (
                  <motion.div
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: 'auto', opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    transition={{ duration: 0.2 }}
                    className="overflow-hidden"
                  >
                    <div className="space-y-3">
                      {Object.entries(datasetInfo.skill_meta).map(([skillName, skillData]) => (
                  <div key={skillName} className="bg-gray-50 rounded-lg p-4 border border-gray-200">
                    <div className="flex items-start justify-between mb-3">
                      <div>
                        <div className="font-semibold text-gray-900">{skillName}</div>
                        <div className="text-xs text-gray-500 font-mono mt-1">
                          ID: {skillData.skill_id}
                        </div>
                      </div>
                      {skillData.grounded && (
                        <span className="px-2 py-1 bg-green-100 text-green-800 text-xs font-medium rounded">
                          Grounded
                        </span>
                      )}
                    </div>

                    <div className="space-y-2">
                      {/* Instruction */}
                      <div>
                        <div className="text-xs font-medium text-gray-600 mb-1">Instruction:</div>
                        <div className="text-sm text-gray-800 bg-white p-2 rounded">
                          {skillData.instruction}
                        </div>
                      </div>

                      {/* Skill Description */}
                      <div>
                        <div className="text-xs font-medium text-gray-600 mb-1">Description:</div>
                        <div className="text-sm text-gray-700">
                          {skillData.skill_description}
                        </div>
                      </div>

                      {/* Initial Condition */}
                      <div>
                        <div className="text-xs font-medium text-gray-600 mb-1">Initial Condition:</div>
                        <div className="text-sm text-gray-700 font-mono bg-white p-2 rounded">
                          {skillData.initial_condition}
                        </div>
                      </div>

                      {/* Terminal Conditions */}
                      <div>
                        <div className="text-xs font-medium text-gray-600 mb-1">Terminal Conditions:</div>
                        <div className="text-sm text-gray-700 font-mono bg-white p-2 rounded">
                          {skillData.terminal_conditions_set}
                        </div>
                      </div>

                      {/* Robot Type */}
                      <div className="flex items-center gap-4 text-sm">
                        <div>
                          <span className="text-gray-600">Robot Type: </span>
                          <span className="font-medium">{skillData.robot_type}</span>
                        </div>
                      </div>

                      {/* Arguments if present */}
                      {skillData.arguments && Object.keys(skillData.arguments).length > 0 && (
                        <div>
                          <div className="text-xs font-medium text-gray-600 mb-1">Arguments:</div>
                          <div className="bg-white p-2 rounded">
                            {Object.entries(skillData.arguments).map(([key, value]) => (
                              <div key={key} className="text-xs">
                                <span className="font-mono text-gray-600">{key}:</span>{' '}
                                <span className="text-gray-800">{JSON.stringify(value)}</span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Metadata if present and has content */}
                      {skillData.metadata && Object.keys(skillData.metadata).length > 0 && (
                        <details className="text-sm">
                          <summary className="cursor-pointer text-xs font-medium text-gray-600 hover:text-gray-800">
                            Additional Metadata
                          </summary>
                          <div className="mt-2 bg-white p-2 rounded">
                            <pre className="text-xs text-gray-600 whitespace-pre-wrap overflow-auto">
                              {JSON.stringify(skillData.metadata, null, 2)}
                            </pre>
                          </div>
                        </details>
                      )}
                    </div>
                  </div>
                ))}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          )}


          {/* Dataset Metadata */}
          <div>
            <h3 className="text-lg font-semibold text-gray-900 mb-3">Dataset Metadata</h3>
            <div className="space-y-3">
              {infoMeta?.created_at && (
                <div className="flex justify-between items-center py-2 border-b border-gray-100">
                  <span className="text-gray-600">Created At</span>
                  <span className="font-medium">
                    {new Date(infoMeta.created_at).toLocaleString()}
                  </span>
                </div>
              )}
              {infoMeta?.description && (
                <div>
                  <div className="text-gray-600 mb-2">Description</div>
                  <div className="bg-gray-50 rounded p-3 text-sm">
                    {infoMeta.description}
                  </div>
                </div>
              )}
            </div>
          </div>
              </div>
            </div>
          </motion.div>
        </>
      )}
    </AnimatePresence>
  );
}
