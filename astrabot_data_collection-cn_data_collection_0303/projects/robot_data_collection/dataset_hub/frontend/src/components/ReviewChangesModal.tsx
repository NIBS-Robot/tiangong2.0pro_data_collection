'use client';

import { Fragment } from 'react';
import { Dialog, Transition } from '@headlessui/react';
import { ExclamationTriangleIcon } from '@heroicons/react/24/outline';
import { EpisodeInfoMeta, EpisodeQuality } from '@/types/api';

interface ReviewChangesModalProps {
  isOpen: boolean;
  onClose: () => void;
  modifiedEpisodes: Record<string, EpisodeInfoMeta>;
  originalEpisodes: EpisodeInfoMeta[];
  onCommit: () => void;
  onDiscard: () => void;
  onRevertEpisode: (episodeId: string) => void;
  isCommitting?: boolean;
}

export default function ReviewChangesModal({
  isOpen,
  onClose,
  modifiedEpisodes,
  originalEpisodes,
  onCommit,
  onDiscard,
  onRevertEpisode,
  isCommitting = false
}: ReviewChangesModalProps) {
  const modifiedCount = Object.keys(modifiedEpisodes).length;

  const getOriginalQuality = (episodeId: string): EpisodeQuality | undefined => {
    const original = originalEpisodes.find(ep => ep.episode_index.toString() === episodeId);
    return original?.quality;
  };

  const getOriginalStartEnd = (episodeId: string) => {
    const original = originalEpisodes.find(ep => ep.episode_index.toString() === episodeId);
    return original?.start_end;
  };

  const getQualityColor = (quality: EpisodeQuality | undefined) => {
    switch (quality) {
      case 'smooth':
        return 'bg-green-100 text-green-800';
      case 'corrected':
        return 'bg-yellow-100 text-yellow-800';
      case 'fail':
        return 'bg-red-100 text-red-800';
      case 'abort':
        return 'bg-purple-100 text-purple-800';
      case 'N/A':
      default:
        return 'bg-gray-100 text-gray-800';
    }
  };

  return (
    <Transition.Root show={isOpen} as={Fragment}>
      <Dialog as="div" className="relative z-50" onClose={onClose}>
        <Transition.Child
          as={Fragment}
          enter="ease-out duration-300"
          enterFrom="opacity-0"
          enterTo="opacity-100"
          leave="ease-in duration-200"
          leaveFrom="opacity-100"
          leaveTo="opacity-0"
        >
          <div className="fixed inset-0 bg-gray-500 bg-opacity-75 transition-opacity" />
        </Transition.Child>

        <div className="fixed inset-0 z-10 overflow-y-auto">
          <div className="flex min-h-full items-end justify-center p-4 text-center sm:items-center sm:p-0">
            <Transition.Child
              as={Fragment}
              enter="ease-out duration-300"
              enterFrom="opacity-0 translate-y-4 sm:translate-y-0 sm:scale-95"
              enterTo="opacity-100 translate-y-0 sm:scale-100"
              leave="ease-in duration-200"
              leaveFrom="opacity-100 translate-y-0 sm:scale-100"
              leaveTo="opacity-0 translate-y-4 sm:translate-y-0 sm:scale-95"
            >
              <Dialog.Panel className="relative transform overflow-hidden rounded-lg bg-white text-left shadow-xl transition-all sm:my-8 sm:w-full sm:max-w-2xl">
                <div className="bg-white px-4 pb-4 pt-5 sm:p-6 sm:pb-4">
                  <div className="sm:flex sm:items-start">
                    <div className="mx-auto flex h-12 w-12 flex-shrink-0 items-center justify-center rounded-full bg-amber-100 sm:mx-0 sm:h-10 sm:w-10">
                      <ExclamationTriangleIcon className="h-6 w-6 text-amber-600" aria-hidden="true" />
                    </div>
                    <div className="mt-3 text-center sm:ml-4 sm:mt-0 sm:text-left flex-1">
                      <Dialog.Title as="h3" className="text-lg font-semibold leading-6 text-gray-900">
                        Review Changes
                      </Dialog.Title>
                      <div className="mt-2">
                        <p className="text-sm text-gray-500">
                          You have {modifiedCount} pending {modifiedCount === 1 ? 'change' : 'changes'}. Review them before committing.
                        </p>
                      </div>

                      {/* Changes List */}
                      <div className="mt-4 max-h-96 overflow-y-auto">
                        <div className="space-y-3">
                          {Object.entries(modifiedEpisodes).map(([episodeId, modifiedEpisode]) => {
                            const originalQuality = getOriginalQuality(episodeId);
                            const originalStartEnd = getOriginalStartEnd(episodeId);
                            const originalEpisode = originalEpisodes.find(ep => ep.episode_index.toString() === episodeId);
                            const hasQualityChange = modifiedEpisode.quality !== originalQuality;
                            const hasFrameRangeChange = modifiedEpisode.start_end &&
                              (modifiedEpisode.start_end.start_frame !== originalStartEnd?.start_frame ||
                               modifiedEpisode.start_end.end_frame !== originalStartEnd?.end_frame);

                            // Check for skill quality changes
                            const skillChanges: Array<{index: number, original: string, modified: string}> = [];
                            if (modifiedEpisode.frame_labels?.skill && originalEpisode?.frame_labels?.skill) {
                              const modifiedSkills = modifiedEpisode.frame_labels.skill.skill_quality;
                              const originalSkills = originalEpisode.frame_labels.skill.skill_quality;

                              modifiedSkills.forEach((quality, index) => {
                                if (quality !== originalSkills[index]) {
                                  skillChanges.push({
                                    index,
                                    original: originalSkills[index],
                                    modified: quality
                                  });
                                }
                              });
                            }
                            const hasSkillChanges = skillChanges.length > 0;

                            return (
                              <div
                                key={episodeId}
                                className="p-3 bg-gray-50 rounded-lg border border-gray-200"
                              >
                                <div className="flex items-center justify-between mb-2">
                                  <span className="font-medium text-gray-900">
                                    Episode {episodeId}
                                  </span>
                                  <button
                                    onClick={() => onRevertEpisode(episodeId)}
                                    className="text-sm text-gray-500 hover:text-gray-700"
                                  >
                                    Revert
                                  </button>
                                </div>

                                <div className="space-y-2">
                                  {hasQualityChange && (
                                    <div className="flex items-center gap-2 text-sm">
                                      <span className="text-gray-600 w-16">Quality:</span>
                                      <span className={`px-2 py-1 rounded-full text-xs font-medium ${getQualityColor(originalQuality)}`}>
                                        {originalQuality}
                                      </span>
                                      <span className="text-gray-500">→</span>
                                      <span className={`px-2 py-1 rounded-full text-xs font-medium ${getQualityColor(modifiedEpisode.quality)}`}>
                                        {modifiedEpisode.quality}
                                      </span>
                                    </div>
                                  )}

                                  {hasFrameRangeChange && (
                                    <div className="flex items-center gap-2 text-sm">
                                      <span className="text-gray-600 w-16">Frames:</span>
                                      <span className="px-2 py-1 bg-gray-200 rounded text-xs font-medium">
                                        {originalStartEnd?.start_frame}-{originalStartEnd?.end_frame}
                                      </span>
                                      <span className="text-gray-500">→</span>
                                      <span className="px-2 py-1 bg-blue-100 text-blue-800 rounded text-xs font-medium">
                                        {modifiedEpisode.start_end?.start_frame}-{modifiedEpisode.start_end?.end_frame}
                                      </span>
                                    </div>
                                  )}

                                  {hasSkillChanges && (
                                    <div className="text-sm">
                                      <span className="text-gray-600">Skill Quality:</span>
                                      <div className="mt-1 ml-4">
                                        <table className="w-full">
                                          <tbody>
                                            {skillChanges.map((change, idx) => {
                                              const skillName = modifiedEpisode.frame_labels?.skill?.skill_sequence[change.index];
                                              const displayName = skillName ? skillName.split('.').pop()?.split('_').slice(0, -1).join('_') || skillName : `Skill ${change.index}`;
                                              return (
                                                <tr key={change.index} className={idx > 0 ? 'border-t border-gray-100' : ''}>
                                                  <td className="py-1 pr-3 w-40 text-right align-middle">
                                                    <span className="text-xs text-gray-600 font-medium truncate block">{displayName}</span>
                                                  </td>
                                                  <td className="py-1 px-2 align-middle">
                                                    <div className="flex items-center justify-center">
                                                      <span className={`inline-block px-2 py-0.5 rounded text-xs font-medium text-center min-w-[65px] ${
                                                        change.original === 'smooth' ? 'bg-green-100 text-green-700' :
                                                        change.original === 'fail' ? 'bg-red-100 text-red-700' :
                                                        change.original === 'corrected' ? 'bg-amber-100 text-amber-700' :
                                                        'bg-gray-100 text-gray-700'
                                                      }`}>
                                                        {change.original}
                                                      </span>
                                                    </div>
                                                  </td>
                                                  <td className="py-1 px-1 align-middle">
                                                    <div className="flex items-center justify-center">
                                                      <span className="text-gray-400">→</span>
                                                    </div>
                                                  </td>
                                                  <td className="py-1 pl-2 align-middle">
                                                    <div className="flex items-center justify-center">
                                                      <span className={`inline-block px-2 py-0.5 rounded text-xs font-medium text-center min-w-[65px] ${
                                                        change.modified === 'smooth' ? 'bg-green-100 text-green-700' :
                                                        change.modified === 'fail' ? 'bg-red-100 text-red-700' :
                                                        change.modified === 'corrected' ? 'bg-amber-100 text-amber-700' :
                                                        'bg-gray-100 text-gray-700'
                                                      }`}>
                                                        {change.modified}
                                                      </span>
                                                    </div>
                                                  </td>
                                                </tr>
                                              );
                                            })}
                                          </tbody>
                                        </table>
                                      </div>
                                    </div>
                                  )}
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
                <div className="bg-gray-50 px-4 py-3 sm:flex sm:flex-row-reverse sm:px-6 gap-2">
                  <button
                    type="button"
                    className={`inline-flex w-full justify-center items-center rounded-md px-3 py-2 text-sm font-semibold text-white shadow-sm sm:w-auto ${
                      isCommitting
                        ? 'bg-gray-400 cursor-not-allowed'
                        : 'bg-green-600 hover:bg-green-500'
                    }`}
                    onClick={onCommit}
                    disabled={isCommitting}
                  >
                    {isCommitting ? (
                      <>
                        <svg className="animate-spin -ml-1 mr-2 h-4 w-4 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                          <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                          <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                        </svg>
                        Saving...
                      </>
                    ) : (
                      'Commit Changes'
                    )}
                  </button>
                  <button
                    type="button"
                    className={`inline-flex w-full justify-center rounded-md px-3 py-2 text-sm font-semibold text-white shadow-sm sm:w-auto ${
                      isCommitting
                        ? 'bg-gray-400 cursor-not-allowed'
                        : 'bg-red-600 hover:bg-red-500'
                    }`}
                    onClick={onDiscard}
                    disabled={isCommitting}
                  >
                    Discard All Changes
                  </button>
                  <button
                    type="button"
                    className={`mt-3 inline-flex w-full justify-center rounded-md bg-white px-3 py-2 text-sm font-semibold text-gray-900 shadow-sm ring-1 ring-inset ring-gray-300 sm:mt-0 sm:w-auto ${
                      isCommitting
                        ? 'opacity-50 cursor-not-allowed'
                        : 'hover:bg-gray-50'
                    }`}
                    onClick={onClose}
                    disabled={isCommitting}
                  >
                    Continue Editing
                  </button>
                </div>
              </Dialog.Panel>
            </Transition.Child>
          </div>
        </div>
      </Dialog>
    </Transition.Root>
  );
}
