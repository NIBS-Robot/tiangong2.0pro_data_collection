'use client';

import { useState, useEffect, createRef, useCallback, useRef } from 'react';
import { useParams, useRouter } from 'next/navigation';
import { motion, AnimatePresence } from 'framer-motion';
import { useAuth } from '@/contexts/AuthContext';
import { useReviewMode } from '@/contexts/ReviewModeContext';
import { useToast } from '@/contexts/ToastContext';
import { DatasetResponse, EpisodeResponse, EpisodeInfoMeta, EpisodeQuality } from '@/types/api';
import { apiClient } from '@/lib/api';
import NextVideoPlayer, { NextVideoPlayerRef } from '@/components/NextVideoPlayer';
import ParquetDataVisualization from '@/components/ParquetDataVisualization';
import DatasetOverviewOverlay from '@/components/DatasetOverviewOverlay';
import HistoryModal from '@/components/HistoryModal';
import InspectionPanel from '@/components/InspectionPanel';
import DatasetHeader from '@/components/layout/DatasetHeader';
import ResponsiveSidebar from '@/components/layout/ResponsiveSidebar';
import ReviewChangesModal from '@/components/ReviewChangesModal';
import CustomSelector, { qualityOptions } from '@/components/CustomSelector';
import UnifiedTimelineControl from '@/components/UnifiedTimelineControl';
import FilterSortPopup, { FilterOptions, SortType } from '@/components/FilterSortPopup';
import KeyboardShortcutsBar from '@/components/KeyboardShortcutsBar';
import { useKeyboardShortcuts } from '@/hooks/useKeyboardShortcuts';
import { useResponsiveLayout } from '@/hooks/useResponsiveLayout';
import { FunnelIcon } from '@heroicons/react/24/outline';
import {
  InformationCircleIcon,
  ArrowLeftIcon,
  CheckCircleIcon,
  ExclamationCircleIcon,
  EyeIcon
} from '@heroicons/react/24/outline';

export default function DatasetPage() {
  const params = useParams();
  const router = useRouter();
  const { isAuthenticated, loading: authLoading, user } = useAuth();
  const { isReviewMode, toggleReviewMode } = useReviewMode();
  const { showToast } = useToast();
  const { layoutState, toggleSidebar } = useResponsiveLayout();
  const datasetPath = Array.isArray(params.path) ? params.path.join('/') : (params.path || '');

  const [dataset, setDataset] = useState<DatasetResponse | null>(null);
  const [selectedEpisode, setSelectedEpisode] = useState<EpisodeResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [episodeLoading, setEpisodeLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [episodeList, setEpisodeList] = useState<number[]>([]);
  const [episodesMetadata, setEpisodesMetadata] = useState<Record<string, EpisodeResponse>>({});
  const [allEpisodesData, setAllEpisodesData] = useState<EpisodeInfoMeta[]>([]);
  const [allEpisodesLoading, setAllEpisodesLoading] = useState(false);
  const [modifiedEpisodes, setModifiedEpisodes] = useState<Record<string, EpisodeInfoMeta>>({});
  const [showReviewModal, setShowReviewModal] = useState(false);
  const [isCommitting, setIsCommitting] = useState(false);
  const [currentFrame, setCurrentFrame] = useState(0);
  const [totalFrames, setTotalFrames] = useState(0);
  const [effectiveStartFrame, setEffectiveStartFrame] = useState(0);
  const [effectiveEndFrame, setEffectiveEndFrame] = useState(0);
  const [effectiveFrameCount, setEffectiveFrameCount] = useState(0);
  const [modifiedStartFrame, setModifiedStartFrame] = useState<number | null>(null);
  const [modifiedEndFrame, setModifiedEndFrame] = useState<number | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [videoRefs, setVideoRefs] = useState<Record<string, React.RefObject<NextVideoPlayerRef | null>>>({});
  const [videoUrls, setVideoUrls] = useState<Record<string, string>>({});
  const [playbackRate, setPlaybackRate] = useState<number>(() => {
    if (typeof window !== 'undefined') {
      const saved = localStorage.getItem('dataset-playback-rate');
      const val = saved ? parseFloat(saved) : 1;
      return isNaN(val) ? 1 : val;
    }
    return 1;
  });
  const [showOverview, setShowOverview] = useState(false);
  const [showHistory, setShowHistory] = useState(false);
  const [showInspection, setShowInspection] = useState(false);
  const [filterOptions, setFilterOptions] = useState<FilterOptions>({
    qualities: [],
    skills: [],
    models: [],
    showReviewed: null
  });
  const [sortType, setSortType] = useState<SortType>('default');
  const [showFilterPopup, setShowFilterPopup] = useState(false);
  const filterButtonRef = useRef<HTMLButtonElement>(null);
  const [filteredEpisodes, setFilteredEpisodes] = useState<number[]>([]);
  const [isDetailsExpanded, setIsDetailsExpanded] = useState(false);
  const [modifiedSkillQualities, setModifiedSkillQualities] = useState<Record<string, Record<number, EpisodeQuality>>>({});
  const [modifiedSegments, setModifiedSegments] = useState<Record<string, Record<string, Array<[number, number]>>>>({});

  // Get the current episode data (modified or original)
  const getCurrentEpisodeData = useCallback((episodeId: string): EpisodeInfoMeta | undefined => {
    if (modifiedEpisodes[episodeId]) {
      return modifiedEpisodes[episodeId];
    }
    return allEpisodesData.find(ep => ep.episode_index.toString() === episodeId) ||
           episodesMetadata[episodeId]?.episode_info?.meta_obj;
  }, [modifiedEpisodes, allEpisodesData, episodesMetadata]);

  // Handle quality change
  const handleQualityChange = useCallback((episodeId: string, newQuality: EpisodeQuality) => {
    const originalData = allEpisodesData.find(ep => ep.episode_index.toString() === episodeId) ||
                        episodesMetadata[episodeId]?.episode_info?.meta_obj;

    if (!originalData) return;

    // Get existing modified episode or create new one
    const existingModified = modifiedEpisodes[episodeId];
    const modifiedEpisode: EpisodeInfoMeta = existingModified ? {
      ...existingModified,
      quality: newQuality
    } : {
      ...originalData,
      quality: newQuality
    };

    // Check if all modifications are back to original
    const isQualityOriginal = newQuality === originalData.quality;
    const isStartEndOriginal = !modifiedEpisode.start_end ||
      (modifiedEpisode.start_end.start_frame === originalData.start_end?.start_frame &&
       modifiedEpisode.start_end.end_frame === originalData.start_end?.end_frame);

    if (isQualityOriginal && isStartEndOriginal) {
      // Remove from modified if everything is back to original
      const newModified = { ...modifiedEpisodes };
      delete newModified[episodeId];
      setModifiedEpisodes(newModified);
    } else {
      // Add to modified episodes
      setModifiedEpisodes(prev => ({
        ...prev,
        [episodeId]: modifiedEpisode
      }));
    }
  }, [allEpisodesData, episodesMetadata, modifiedEpisodes]);

  // Handle skill quality change
  const handleSkillQualityChange = useCallback((episodeId: string, skillIndex: number, newQuality: EpisodeQuality) => {
    const originalData = allEpisodesData.find(ep => ep.episode_index.toString() === episodeId) ||
                        episodesMetadata[episodeId]?.episode_info?.meta_obj;

    if (!originalData || !originalData.frame_labels?.skill) return;

    // Update modified skill qualities for this episode
    const episodeSkillQualities = modifiedSkillQualities[episodeId] || {};
    const updatedQualities = { ...episodeSkillQualities, [skillIndex]: newQuality };

    // Check if quality is back to original
    const originalQuality = originalData.frame_labels.skill.skill_quality[skillIndex];
    if (newQuality === originalQuality) {
      delete updatedQualities[skillIndex];
    }

    // Update state
    if (Object.keys(updatedQualities).length === 0) {
      const newModifiedSkills = { ...modifiedSkillQualities };
      delete newModifiedSkills[episodeId];
      setModifiedSkillQualities(newModifiedSkills);
    } else {
      setModifiedSkillQualities(prev => ({
        ...prev,
        [episodeId]: updatedQualities
      }));
    }

    // Update the modified episodes to track changes
    const existingModified = modifiedEpisodes[episodeId];
    const hasSkillModifications = Object.keys(updatedQualities).length > 0;

    if (hasSkillModifications || existingModified) {
      const modifiedEpisode: EpisodeInfoMeta = existingModified ? { ...existingModified } : { ...originalData };

      // Create updated frame labels with modified skill qualities
      if (modifiedEpisode.frame_labels?.skill) {
        const updatedSkillQuality = [...originalData.frame_labels.skill.skill_quality];
        Object.entries(updatedQualities).forEach(([idx, quality]) => {
          updatedSkillQuality[parseInt(idx)] = quality;
        });

        modifiedEpisode.frame_labels = {
          ...modifiedEpisode.frame_labels,
          skill: {
            ...modifiedEpisode.frame_labels.skill,
            skill_quality: updatedSkillQuality
          }
        };
      }

      setModifiedEpisodes(prev => ({
        ...prev,
        [episodeId]: modifiedEpisode
      }));
    } else if (!hasSkillModifications && existingModified) {
      // Check if we can remove from modified episodes
      const isQualityOriginal = (existingModified as EpisodeInfoMeta).quality === originalData.quality;
      const isStartEndOriginal = !(existingModified as EpisodeInfoMeta).start_end ||
        ((existingModified as EpisodeInfoMeta).start_end!.start_frame === originalData.start_end?.start_frame &&
         (existingModified as EpisodeInfoMeta).start_end!.end_frame === originalData.start_end?.end_frame);

      if (isQualityOriginal && isStartEndOriginal) {
        const newModified = { ...modifiedEpisodes };
        delete newModified[episodeId];
        setModifiedEpisodes(newModified);
      }
    }
  }, [allEpisodesData, episodesMetadata, modifiedSkillQualities, modifiedEpisodes]);

  // Handle frame range change
  const handleFrameRangeChange = useCallback((episodeId: string, startFrame: number, endFrame: number) => {
    const originalData = allEpisodesData.find(ep => ep.episode_index.toString() === episodeId) ||
                        episodesMetadata[episodeId]?.episode_info?.meta_obj;

    if (!originalData) return;

    // Get existing modified episode or create new one
    const existingModified = modifiedEpisodes[episodeId];
    const modifiedEpisode: EpisodeInfoMeta = existingModified ? {
      ...existingModified,
      start_end: { start_frame: startFrame, end_frame: endFrame }
    } : {
      ...originalData,
      start_end: { start_frame: startFrame, end_frame: endFrame }
    };

    // Check if all modifications are back to original
    const isQualityOriginal = modifiedEpisode.quality === originalData.quality;
    const isStartEndOriginal = startFrame === originalData.start_end?.start_frame &&
                              endFrame === originalData.start_end?.end_frame;

    if (isQualityOriginal && isStartEndOriginal) {
      // Remove from modified if everything is back to original
      const newModified = { ...modifiedEpisodes };
      delete newModified[episodeId];
      setModifiedEpisodes(newModified);
      setModifiedStartFrame(null);
      setModifiedEndFrame(null);
    } else {
      // Add to modified episodes
      setModifiedEpisodes(prev => ({
        ...prev,
        [episodeId]: modifiedEpisode
      }));
      setModifiedStartFrame(startFrame);
      setModifiedEndFrame(endFrame);
    }
  }, [allEpisodesData, episodesMetadata, modifiedEpisodes]);

  // Handle segment changes
  const handleSegmentsChange = useCallback((episodeId: string, newSegments: Record<string, Array<[number, number]>>) => {
    const originalData = allEpisodesData.find(ep => ep.episode_index.toString() === episodeId) ||
                        episodesMetadata[episodeId]?.episode_info?.meta_obj;

    if (!originalData) return;

    // Get existing modified episode or create new one
    const existingModified = modifiedEpisodes[episodeId];
    const modifiedEpisode: EpisodeInfoMeta = existingModified ? {
      ...existingModified,
      segments: newSegments
    } : {
      ...originalData,
      segments: newSegments
    };

    // Check if segments are back to original
    const areSegmentsOriginal = JSON.stringify(newSegments) === JSON.stringify(originalData.segments || {});
    const isQualityOriginal = modifiedEpisode.quality === originalData.quality;
    const isStartEndOriginal = !modifiedEpisode.start_end ||
      (modifiedEpisode.start_end.start_frame === originalData.start_end?.start_frame &&
       modifiedEpisode.start_end.end_frame === originalData.start_end?.end_frame);

    if (isQualityOriginal && isStartEndOriginal && areSegmentsOriginal) {
      // Remove from modified if everything is back to original
      const newModified = { ...modifiedEpisodes };
      delete newModified[episodeId];
      setModifiedEpisodes(newModified);
    } else {
      // Add to modified episodes
      setModifiedEpisodes(prev => ({
        ...prev,
        [episodeId]: modifiedEpisode
      }));
    }

    // Track segment modifications separately for UI state
    setModifiedSegments(prev => ({
      ...prev,
      [episodeId]: newSegments
    }));
  }, [allEpisodesData, episodesMetadata, modifiedEpisodes]);

  // Handle committing changes
  const handleCommitChanges = useCallback(async () => {
    if (!user?.email) {
      showToast('error', 'Authentication Error', 'User email not found. Please log in again.');
      return;
    }

    setIsCommitting(true);

    try {
      // Prepare the episodes array from modifiedEpisodes
      const episodesToUpdate = Object.values(modifiedEpisodes);

      if (episodesToUpdate.length === 0) {
        setShowReviewModal(false);
        return;
      }

      // Generate commit message based on what was changed
      const generateCommitMessage = () => {
        const count = episodesToUpdate.length;
        const qualityChanges = episodesToUpdate.filter(ep => {
          const original = allEpisodesData.find(orig => orig.episode_index === ep.episode_index);
          return original && original.quality !== ep.quality;
        }).length;

        const trimChanges = episodesToUpdate.filter(ep => {
          const original = allEpisodesData.find(orig => orig.episode_index === ep.episode_index);
          return original && (
            original.start_end?.start_frame !== ep.start_end?.start_frame ||
            original.start_end?.end_frame !== ep.start_end?.end_frame
          );
        }).length;

        const segmentChanges = episodesToUpdate.filter(ep => {
          const original = allEpisodesData.find(orig => orig.episode_index === ep.episode_index);
          return original && JSON.stringify(original.segments || {}) !== JSON.stringify(ep.segments || {});
        }).length;

        const reviewOnlyChanges = episodesToUpdate.filter(ep => {
          const original = allEpisodesData.find(orig => orig.episode_index === ep.episode_index);
          return original &&
            original.quality === ep.quality &&
            original.start_end?.start_frame === ep.start_end?.start_frame &&
            original.start_end?.end_frame === ep.start_end?.end_frame &&
            JSON.stringify(original.segments || {}) === JSON.stringify(ep.segments || {}) &&
            !original.reviewer && ep.reviewer;
        }).length;

        const changes = [];
        if (qualityChanges > 0) changes.push(`${qualityChanges} quality update${qualityChanges > 1 ? 's' : ''}`);
        if (trimChanges > 0) changes.push(`${trimChanges} trim adjustment${trimChanges > 1 ? 's' : ''}`);
        if (segmentChanges > 0) changes.push(`${segmentChanges} segment edit${segmentChanges > 1 ? 's' : ''}`);
        if (reviewOnlyChanges > 0) changes.push(`${reviewOnlyChanges} marked as reviewed`);

        const changeStr = changes.length > 0 ? ` (${changes.join(', ')})` : '';
        return `Review: Updated ${count} episode${count > 1 ? 's' : ''}${changeStr} in ${datasetPath.split('/').pop()}`;
      };

      // Branch is second segment in dataset path
      const branch = datasetPath.split('/')[1] || 'main';

      // Call the API with commit message
      const response = await apiClient.bulkUpdateEpisodes(datasetPath, {
        episodes: episodesToUpdate,
        reviewer_email: user.email,
        commit_message: generateCommitMessage(),
        branch: branch
      });

      if (response.success) {
        // Update the allEpisodesData with the returned updated episodes
        setAllEpisodesData(prevData => {
          const updatedMap = new Map(
            response.updated_episodes.map(ep => [ep.episode_index, ep])
          );

          return prevData.map(episode =>
            updatedMap.has(episode.episode_index)
              ? updatedMap.get(episode.episode_index)!
              : episode
          );
        });

        // Clear modified episodes
        setModifiedEpisodes({});
        setShowReviewModal(false);

        // Show success message with animation
        // Show success with commit info if available
        const successMessage = response.commit_id
          ? `Updated ${response.updated_count} episode${response.updated_count !== 1 ? 's' : ''} and committed to LakeFS`
          : `Updated ${response.updated_count} episode${response.updated_count !== 1 ? 's' : ''}`;

        showToast(
          'success',
          'Changes Saved Successfully',
          successMessage,
          5000
        );

        // Exit review mode after successful commit for a natural flow
        if (isReviewMode) {
          setTimeout(() => {
            toggleReviewMode();
          }, 500); // Small delay for smoother transition
        }
      } else {
        throw new Error(response.error || 'Failed to update episodes');
      }
    } catch (error) {
      console.error('Failed to commit changes:', error);
      showToast(
        'error',
        'Failed to Save Changes',
        error instanceof Error ? error.message : 'An unexpected error occurred',
        7000
      );
    } finally {
      setIsCommitting(false);
    }
  }, [modifiedEpisodes, datasetPath, user, showToast, isReviewMode, toggleReviewMode, allEpisodesData]);

  // Handle discarding all changes
  const handleDiscardChanges = useCallback(() => {
    setModifiedEpisodes({});
    setShowReviewModal(false);
  }, []);

  // Handle reverting a single episode
  const handleRevertEpisode = useCallback((episodeId: string) => {
    const newModified = { ...modifiedEpisodes };
    delete newModified[episodeId];
    setModifiedEpisodes(newModified);
  }, [modifiedEpisodes]);

  // Handle marking episode as reviewed and advance to next
  const handleMarkEpisodeAsReviewed = useCallback(() => {
    if (!isReviewMode || !selectedEpisode || !user?.email) return;

    const episodeId = selectedEpisode.episode_id;
    const originalData = allEpisodesData.find(ep => ep.episode_index.toString() === episodeId) ||
                        episodesMetadata[episodeId]?.episode_info?.meta_obj;

    if (!originalData) return;

    // Create a modified episode with just the reviewer field set
    const modifiedEpisode = {
      ...originalData,
      reviewer: user.email  // Set the reviewer to current user
    };

    // Add to modified episodes (even if only reviewer field changed)
    setModifiedEpisodes(prev => ({
      ...prev,
      [episodeId]: modifiedEpisode
    }));

    showToast(
      'success',
      'Episode Marked as Reviewed',
      `Episode ${episodeId} marked as reviewed. Remember to commit changes when done.`,
      3000
    );

    // Auto-advance to next episode
    const currentIndex = filteredEpisodes.indexOf(parseInt(episodeId));
    if (currentIndex < filteredEpisodes.length - 1) {
      const nextEpisodeId = filteredEpisodes[currentIndex + 1];
      // Directly fetch the next episode
      setEpisodeLoading(true);
      apiClient.getEpisode(datasetPath || '', nextEpisodeId.toString())
        .then(response => {
          setSelectedEpisode(response);
          setEpisodeLoading(false);
        })
        .catch(error => {
          console.error('Failed to fetch next episode:', error);
          setEpisodeLoading(false);
        });
    } else {
      // If this was the last episode, show completion message
      showToast(
        'info',
        'Review Complete',
        'All episodes have been marked. Don\'t forget to commit your changes!',
        5000
      );
    }
  }, [isReviewMode, selectedEpisode, user, allEpisodesData, episodesMetadata, showToast, filteredEpisodes, setEpisodeLoading, datasetPath]);

  // Redirect to auth if not authenticated
  useEffect(() => {
    if (!isAuthenticated && !authLoading) {
      router.push('/auth');
    }
  }, [isAuthenticated, authLoading, router]);

  const fetchDataset = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await apiClient.getDataset(datasetPath || '');
      setDataset(response);

      if (response.exists && response.dataset_info?.info_meta) {
        // Extract episode count from dataset metadata
        const infoMeta = response.dataset_info.info_meta;
        const episodeCount = infoMeta.total_episodes || 0;
        const episodes = Array.from({ length: episodeCount }, (_, i) => i);
        setEpisodeList(episodes);

        // Fetch all episodes metadata
        setAllEpisodesLoading(true);
        try {
          const allEpisodesResponse = await apiClient.getAllEpisodes(datasetPath || '');
          if (allEpisodesResponse.episodes) {
            setAllEpisodesData(allEpisodesResponse.episodes);

            // Pre-populate episodesMetadata with review status
            const metadataMap: Record<string, EpisodeResponse> = {};
            allEpisodesResponse.episodes.forEach((episode) => {
              metadataMap[episode.episode_index.toString()] = {
                episode_id: episode.episode_index.toString(),
                dataset_path: datasetPath || '',
                exists: true,
                episode_info: {
                  meta: { ...episode },
                  meta_obj: episode,
                  videos_path: {},
                  parquet_path: ''
                }
              };
            });
            setEpisodesMetadata(metadataMap);
          }
        } catch (err) {
          console.error('Failed to fetch all episodes metadata:', err);
        } finally {
          setAllEpisodesLoading(false);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load dataset');
    } finally {
      setLoading(false);
    }
  }, [datasetPath]);

  const fetchEpisode = useCallback(async (episodeId: string) => {
    setEpisodeLoading(true);
    try {
      const response = await apiClient.getEpisode(datasetPath || '', episodeId);
      setSelectedEpisode(response);

      // Store episode metadata for the list view
      setEpisodesMetadata(prev => ({
        ...prev,
        [episodeId]: response
      }));

      // Create new video refs for this episode's videos and fetch presigned URLs
      if (response.exists && response.episode_info?.videos_path) {
        const newVideoRefs: Record<string, React.RefObject<NextVideoPlayerRef | null>> = {};
        const newVideoUrls: Record<string, string> = {};

        // Fetch presigned URLs for all videos in parallel
        const videoPromises = Object.entries(response.episode_info.videos_path).map(async ([key, path]) => {
          newVideoRefs[key] = createRef<NextVideoPlayerRef | null>();
          try {
            const url = await apiClient.getFileStreamUrlWithDataset(datasetPath || '', path);
            newVideoUrls[key] = url;
          } catch (err) {
            console.error(`Failed to fetch video URL for ${key}:`, err);
            // Fallback to direct stream URL
            newVideoUrls[key] = apiClient.getDirectStreamUrl(`${datasetPath}/${path}`);
          }
        });

        await Promise.all(videoPromises);
        setVideoRefs(newVideoRefs);
        setVideoUrls(newVideoUrls);
      } else {
        setVideoRefs({});
        setVideoUrls({});
      }

      // Extract frame information from episode metadata
      if (response.exists && response.episode_info) {
        // Use structured metadata first, then fall back to raw metadata
        const totalFrameCount = response.episode_info.meta_obj?.length ||
                               (response.episode_info.meta?.length as number | undefined) ||
                               (response.episode_info.meta?.total_frames as number | undefined) ||
                               (response.episode_info.meta?.frame_count as number | undefined) || 0;
        setTotalFrames(totalFrameCount);

        // Set up effective frame range based on start_end
        const startEnd = response.episode_info.meta_obj?.start_end;
        let startFrame = 0;
        let endFrame = totalFrameCount - 1;

        if (startEnd) {
          startFrame = startEnd.start_frame;
          endFrame = startEnd.end_frame;
        }

        setEffectiveStartFrame(startFrame);
        setEffectiveEndFrame(endFrame);

        // In review mode, show full video range for editing
        if (isReviewMode) {
          setEffectiveFrameCount(totalFrameCount);
          setModifiedStartFrame(startFrame);
          setModifiedEndFrame(endFrame);
        } else {
          setEffectiveFrameCount(endFrame - startFrame + 1);
          setModifiedStartFrame(null);
          setModifiedEndFrame(null);
        }

        setCurrentFrame(0); // Current frame is now relative to the effective range
        setIsPlaying(false);
      }
    } catch (err) {
      console.error('Failed to load episode:', err);
    } finally {
      setEpisodeLoading(false);
    }
  }, [datasetPath, isReviewMode]);

  const handleEpisodeClick = (episodeId: number) => {
    fetchEpisode(episodeId.toString());
  };

  const handleFrameChange = (frame: number) => {
    const newFrame = Math.max(0, Math.min(frame, effectiveFrameCount - 1));
    setCurrentFrame(newFrame);

    // Calculate the absolute frame in the video (relative to the total video)
    const absoluteFrame = effectiveStartFrame + newFrame;

    // Update all loaded videos to the new frame
    Object.values(videoRefs).forEach(videoRef => {
      if (videoRef.current && videoRef.current.duration > 0 && totalFrames > 0) {
        const frameTime = (absoluteFrame / totalFrames) * videoRef.current.duration;
        // console.log(`set frameTime for ${videoRef.current.videoElement?.src}: ${frameTime}`);
        // TODO (C.C): Doing this multiple times without toggle play/pause is not working
        videoRef.current.setCurrentTime(frameTime);
      }
    });
  };

  // Apply playbackRate to all current video elements when it changes or when refs update
  useEffect(() => {
    Object.values(videoRefs).forEach(videoRef => {
      const el = videoRef.current?.videoElement;
      if (el) {
        try {
          el.playbackRate = playbackRate;
        } catch {
          // ignore if element not ready yet
        }
      }
    });
  }, [videoRefs, playbackRate]);

  const handlePlaybackRateChange = (rate: number) => {
    setPlaybackRate(rate);
    if (typeof window !== 'undefined') {
      localStorage.setItem('dataset-playback-rate', String(rate));
    }
    // Immediate apply to current refs
    Object.values(videoRefs).forEach(videoRef => {
      const el = videoRef.current?.videoElement;
      if (el) {
        el.playbackRate = rate;
      }
    });
  };

  const togglePlayPause = useCallback(() => {
    setIsPlaying(prevIsPlaying => {
      const newPlayingState = !prevIsPlaying;

      // Directly play/pause all video elements
      Object.values(videoRefs).forEach(videoRef => {
        if (videoRef.current) {
          if (newPlayingState) {
            videoRef.current.play().catch(console.error);
          } else {
            videoRef.current.pause();
          }
        }
      });

      return newPlayingState;
    });
  }, [videoRefs]);

  const goToNextFrame = () => {
    if (currentFrame < effectiveFrameCount - 1) {
      handleFrameChange(currentFrame + 1);
    }
  };

  const goToPreviousFrame = () => {
    if (currentFrame > 0) {
      handleFrameChange(currentFrame - 1);
    }
  };

  const getVideoUrl = (key: string) => {
    // Return presigned URL from state
    return videoUrls[key] || '';
  };

  // Update currentFrame based on video playback
  useEffect(() => {
    if (isPlaying && totalFrames > 0 && effectiveFrameCount > 0) {
      // Find the first video to track time from
      const firstVideoRef = Object.values(videoRefs).find(videoRef =>
        videoRef.current && videoRef.current.duration > 0
      );
      if (firstVideoRef?.current) {
        const firstVideo = firstVideoRef.current;
        const handleTimeUpdate = () => {
          if (firstVideo.duration > 0 && totalFrames > 0) {
            const progress = firstVideo.currentTime / firstVideo.duration;
            const absoluteFrameNumber = Math.floor(progress * totalFrames);

            // Convert absolute frame to relative frame within effective range
            const relativeFrame = absoluteFrameNumber - effectiveStartFrame;
            const clampedRelativeFrame = Math.max(0, Math.min(relativeFrame, effectiveFrameCount - 1));

            setCurrentFrame(clampedRelativeFrame);

            // Stop if we've reached the end of the effective range or video ended
            if (absoluteFrameNumber >= effectiveEndFrame || firstVideo.ended) {
              setIsPlaying(false);
            }
          }
        };

        const videoElement = firstVideo.videoElement;
        if (videoElement) {
          videoElement.addEventListener('timeupdate', handleTimeUpdate);
          videoElement.addEventListener('ended', () => setIsPlaying(false));

          return () => {
            videoElement.removeEventListener('timeupdate', handleTimeUpdate);
            videoElement.removeEventListener('ended', () => setIsPlaying(false));
          };
        }
      }
    }
  }, [isPlaying, totalFrames, effectiveFrameCount, effectiveStartFrame, effectiveEndFrame, videoRefs]);

  // Extract unique skills from all episodes
  const availableSkills = useCallback(() => {
    const skills = new Set<string>();
    allEpisodesData.forEach(episode => {
      if (episode.frame_labels?.skill?.skill_sequence) {
        episode.frame_labels.skill.skill_sequence.forEach(skill => {
          if (skill && skill !== 'None') {
            skills.add(skill);
          }
        });
      }
    });
    return Array.from(skills).sort();
  }, [allEpisodesData]);

  // Extract unique models from all episodes
  const availableModels = useCallback(() => {
    const models = new Set<string>();
    allEpisodesData.forEach(episode => {
      // Add empty string for episodes without model_name (will show as "Unspecified")
      const modelName = episode.model_name || '';
      models.add(modelName);
    });
    return Array.from(models).sort((a, b) => {
      // Sort with empty string (unspecified) first
      if (a === '' && b !== '') return -1;
      if (a !== '' && b === '') return 1;
      return a.localeCompare(b);
    });
  }, [allEpisodesData]);

  // Filter and sort episodes
  useEffect(() => {
    let filtered = [...episodeList];

    // Apply quality filter
    if (filterOptions.qualities.length > 0) {
      filtered = filtered.filter(episodeId => {
        const episodeData = getCurrentEpisodeData(episodeId.toString());
        const quality = episodeData?.quality || 'N/A';
        return filterOptions.qualities.includes(quality);
      });
    }

    // Apply skill filter
    if (filterOptions.skills.length > 0) {
      filtered = filtered.filter(episodeId => {
        const episodeData = allEpisodesData.find(ep => ep.episode_index === episodeId) ||
                           episodesMetadata[episodeId.toString()]?.episode_info?.meta_obj;
        if (episodeData?.frame_labels?.skill?.skill_sequence) {
          return filterOptions.skills.some(skill =>
            episodeData.frame_labels.skill.skill_sequence.includes(skill)
          );
        }
        return false;
      });
    }

    // Apply model filter
    if (filterOptions.models && filterOptions.models.length > 0) {
      filtered = filtered.filter(episodeId => {
        const episodeData = getCurrentEpisodeData(episodeId.toString());
        const modelName = episodeData?.model_name || '';
        return filterOptions.models.includes(modelName);
      });
    }

    // Apply review status filter
    if (filterOptions.showReviewed !== null) {
      filtered = filtered.filter(episodeId => {
        const episodeData = allEpisodesData.find(ep => ep.episode_index === episodeId) ||
                           episodesMetadata[episodeId.toString()]?.episode_info?.meta_obj;
        const isReviewed = !!episodeData?.reviewer;
        return filterOptions.showReviewed === isReviewed;
      });
    }

    // Apply sorting
    if (sortType === 'random') {
      // Fisher-Yates shuffle
      const shuffled = [...filtered];
      for (let i = shuffled.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
      }
      filtered = shuffled;
    }

    setFilteredEpisodes(filtered);
  }, [episodeList, filterOptions, sortType, getCurrentEpisodeData, allEpisodesData, episodesMetadata]);

  useEffect(() => {
    if (datasetPath && isAuthenticated) {
      fetchDataset();
    }
  }, [datasetPath, fetchDataset, isAuthenticated]);

  // Auto-select first episode when episodes are loaded
  useEffect(() => {
    if (filteredEpisodes.length > 0 && !selectedEpisode) {
      fetchEpisode(filteredEpisodes[0].toString());
    }
  }, [filteredEpisodes, selectedEpisode, fetchEpisode]);

  // Update frame counts when review mode changes
  useEffect(() => {
    if (selectedEpisode && totalFrames > 0) {
      if (isReviewMode) {
        setEffectiveFrameCount(totalFrames);
        setModifiedStartFrame(effectiveStartFrame);
        setModifiedEndFrame(effectiveEndFrame);
      } else {
        setEffectiveFrameCount(effectiveEndFrame - effectiveStartFrame + 1);
        setModifiedStartFrame(null);
        setModifiedEndFrame(null);
      }
    }
  }, [isReviewMode, selectedEpisode, totalFrames, effectiveStartFrame, effectiveEndFrame]);

  // Keyboard shortcuts implementation
  const navigateToEpisode = useCallback((episodeIndex: number) => {
    if (episodeIndex >= 0 && episodeIndex < filteredEpisodes.length) {
      const episodeId = filteredEpisodes[episodeIndex];
      setEpisodeLoading(true);

      // If we have the metadata, use it
      if (episodesMetadata[episodeId.toString()]) {
        setSelectedEpisode(episodesMetadata[episodeId.toString()]);
        setEpisodeLoading(false);
      } else {
        // Otherwise fetch it
        apiClient.getEpisode(datasetPath || '', episodeId.toString())
          .then(response => {
            setSelectedEpisode(response);
            // Store in metadata cache
            setEpisodesMetadata(prev => ({
              ...prev,
              [episodeId.toString()]: response
            }));
            setEpisodeLoading(false);
          })
          .catch(() => {
            showToast('error', 'Failed to load episode');
            setEpisodeLoading(false);
          });
      }
    }
  }, [filteredEpisodes, episodesMetadata, datasetPath, showToast]);

  const handleNextEpisode = useCallback(() => {
    if (selectedEpisode) {
      const currentIndex = filteredEpisodes.indexOf(parseInt(selectedEpisode.episode_id));
      if (currentIndex < filteredEpisodes.length - 1) {
        navigateToEpisode(currentIndex + 1);
      }
    }
  }, [selectedEpisode, filteredEpisodes, navigateToEpisode]);

  const handlePreviousEpisode = useCallback(() => {
    if (selectedEpisode) {
      const currentIndex = filteredEpisodes.indexOf(parseInt(selectedEpisode.episode_id));
      if (currentIndex > 0) {
        navigateToEpisode(currentIndex - 1);
      }
    }
  }, [selectedEpisode, filteredEpisodes, navigateToEpisode]);

  const handleJumpForward = useCallback(() => {
    if (selectedEpisode) {
      const currentIndex = filteredEpisodes.indexOf(parseInt(selectedEpisode.episode_id));
      navigateToEpisode(Math.min(currentIndex + 5, filteredEpisodes.length - 1));
    }
  }, [selectedEpisode, filteredEpisodes, navigateToEpisode]);

  const handleJumpBackward = useCallback(() => {
    if (selectedEpisode) {
      const currentIndex = filteredEpisodes.indexOf(parseInt(selectedEpisode.episode_id));
      navigateToEpisode(Math.max(currentIndex - 5, 0));
    }
  }, [selectedEpisode, filteredEpisodes, navigateToEpisode]);

  const handleFirstEpisode = useCallback(() => {
    if (filteredEpisodes.length > 0) {
      navigateToEpisode(0);
    }
  }, [filteredEpisodes, navigateToEpisode]);

  const handleLastEpisode = useCallback(() => {
    if (filteredEpisodes.length > 0) {
      navigateToEpisode(filteredEpisodes.length - 1);
    }
  }, [filteredEpisodes, navigateToEpisode]);

  const handleNextUnreviewed = useCallback(() => {
    // Find next unreviewed episode
    const currentIndex = selectedEpisode ? filteredEpisodes.indexOf(parseInt(selectedEpisode.episode_id)) : -1;

    for (let i = currentIndex + 1; i < filteredEpisodes.length; i++) {
      const episodeId = filteredEpisodes[i].toString();
      const episodeData = allEpisodesData.find(ep => ep.episode_index.toString() === episodeId);

      // Check if episode has no modifications (unreviewed)
      if (episodeData && !modifiedEpisodes[episodeId]) {
        navigateToEpisode(i);
        return;
      }
    }

    showToast('info', 'No more unreviewed episodes');
  }, [selectedEpisode, filteredEpisodes, allEpisodesData, modifiedEpisodes, navigateToEpisode, showToast]);

  const handleSetQualityShortcut = useCallback((quality: EpisodeQuality) => {
    if (selectedEpisode) {
      handleQualityChange(selectedEpisode.episode_id, quality);
      showToast('success', `Episode marked as ${quality}`);
    }
  }, [selectedEpisode, handleQualityChange, showToast]);

  const handlePlayPause = useCallback(() => {
    // Use the existing togglePlayPause function that syncs with UI
    togglePlayPause();
  }, [togglePlayPause]);

  const handleSeekForward = useCallback(() => {
    // Seek forward 1 second in the video
    Object.values(videoRefs).forEach(videoRef => {
      if (videoRef.current?.videoElement) {
        const video = videoRef.current.videoElement;
        video.currentTime = Math.min(video.currentTime + 1, video.duration);
      }
    });

    // Update frame position
    if (totalFrames > 0) {
      const newFrame = Math.min(currentFrame + Math.floor(totalFrames / 10), totalFrames - 1);
      setCurrentFrame(newFrame);
    }
  }, [videoRefs, currentFrame, totalFrames]);

  const handleSeekBackward = useCallback(() => {
    // Seek backward 1 second in the video
    Object.values(videoRefs).forEach(videoRef => {
      if (videoRef.current?.videoElement) {
        const video = videoRef.current.videoElement;
        video.currentTime = Math.max(video.currentTime - 1, 0);
      }
    });

    // Update frame position
    if (totalFrames > 0) {
      const newFrame = Math.max(currentFrame - Math.floor(totalFrames / 10), 0);
      setCurrentFrame(newFrame);
    }
  }, [videoRefs, currentFrame, totalFrames]);

  const handleMarkReviewedAndNext = useCallback(() => {
    // Mark current episode as reviewed (by committing any changes)
    if (selectedEpisode) {
      // If there are modifications, commit them
      if (Object.keys(modifiedEpisodes).length > 0) {
        handleCommitChanges();
      }

      // Show feedback
      showToast('success', `Episode ${selectedEpisode.episode_id} marked as reviewed`);

      // Navigate to next episode after a short delay
      setTimeout(() => {
        handleNextEpisode();
      }, 300);
    }
  }, [selectedEpisode, modifiedEpisodes, handleCommitChanges, handleNextEpisode, showToast]);

  const [showKeyboardHelp, setShowKeyboardHelp] = useState(false);

  // Use the keyboard shortcuts hook
  const { shortcuts } = useKeyboardShortcuts({
    onSetQuality: handleSetQualityShortcut,
    onPlayPause: handlePlayPause,
    onSeekForward: handleSeekForward,
    onSeekBackward: handleSeekBackward,
    onToggleReviewMode: toggleReviewMode,
    onOpenFilter: () => setShowFilterPopup(true),
    onShowHelp: () => setShowKeyboardHelp(true),
    enabled: !showReviewModal && !showKeyboardHelp && !showFilterPopup
  });

  // Show loading state while checking authentication
  if (authLoading) {
    return (
      <div className="min-h-screen bg-gray-100 p-4">
        <div className="max-w-7xl mx-auto">
          <div className="flex items-center justify-center h-64">
            <div className="text-gray-500">Loading...</div>
          </div>
        </div>
      </div>
    );
  }

  // Don't render anything if not authenticated (redirect is in progress)
  if (!isAuthenticated) {
    return null;
  }

  if (loading) {
    return (
      <div className="min-h-screen bg-gray-100 p-4">
        <div className="max-w-7xl mx-auto">
          <div className="flex items-center justify-center h-64">
            <div className="text-gray-500">Loading dataset...</div>
          </div>
        </div>
      </div>
    );
  }

  if (error || !dataset?.exists) {
    return (
      <div className="min-h-screen bg-gray-100 p-4">
        <div className="max-w-7xl mx-auto">
          <button
            onClick={() => router.back()}
            className="mb-4 flex items-center gap-2 text-gray-600 hover:text-gray-900"
          >
            <ArrowLeftIcon className="w-4 h-4" />
            Back
          </button>
          <div className="bg-red-50 border border-red-200 rounded-lg p-6">
            <div className="text-red-800">
              {error || 'Dataset not found'}
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className={`min-h-screen ${isReviewMode ? 'bg-orange-50' : 'bg-gray-100'}`}>
      {/* Unified Header */}
      <DatasetHeader
        datasetPath={datasetPath}
        modifiedCount={Object.keys(modifiedEpisodes).length}
        onReviewChanges={() => setShowReviewModal(true)}
        onShowOverview={() => setShowOverview(true)}
        onShowHistory={() => setShowHistory(true)}
        onShowInspection={() => setShowInspection(true)}
        sidebar={{
          isOpen: !layoutState.isSidebarCollapsed && !layoutState.isMobileOverlayOpen,
          onToggle: toggleSidebar
        }}
      />

      {/* Review Mode Indicator */}
      {isReviewMode && (
        <div className="bg-orange-200 border-b border-orange-300 px-4 py-2 mt-16 fixed top-0 left-0 right-0 z-40">
          <div className="max-w-full mx-auto">
            <div className="flex items-center gap-2 text-orange-900 text-sm">
              <EyeIcon className="w-4 h-4" />
              <span className="font-medium">Review Mode Active</span>
              <span className="text-orange-700">- Enhanced visualization for data review</span>
            </div>
          </div>
        </div>
      )}

      <div className="max-w-full mx-auto p-2 pt-20">
        <div className="flex gap-3 h-[calc(100vh-140px)]">
          {/* Side Panel wrapped with ResponsiveSidebar */}
          <ResponsiveSidebar
            layoutState={layoutState}
            onToggle={toggleSidebar}
          >
            <div className={`${isReviewMode ? 'bg-orange-50 border-b border-orange-200' : 'bg-white border-b border-gray-200'} p-3`}>
              <div className="flex items-center gap-2 mb-2">
                <InformationCircleIcon className="w-4 h-4 text-gray-400" />
                <h2 className="font-medium text-gray-900 text-sm">Dataset Info</h2>
              </div>
              {dataset.dataset_info?.info_meta && (
                <div className="space-y-1 text-xs">
                  <div className="flex justify-between">
                    <span className="text-gray-500">Episodes:</span>
                    <span className="font-medium">
                      {dataset.dataset_info.info_meta.total_episodes || 0}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-500">Created:</span>
                    <span className="font-medium">
                      {dataset.dataset_info.info_meta.created_at
                        ? new Date(dataset.dataset_info.info_meta.created_at).toLocaleDateString()
                        : 'Unknown'
                      }
                    </span>
                  </div>
                  {dataset.dataset_info.info_meta.description && (
                    <div>
                      <span className="text-gray-500">Description:</span>
                      <p className="text-gray-900 mt-1 text-xs">
                        {dataset.dataset_info.info_meta.description}
                      </p>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Episode List */}
            <div className="flex-1 overflow-auto">
              <div className="p-2">
                <div className="flex items-center justify-between mb-2 px-1">
                  <h3 className="font-medium text-gray-900 text-sm">Episodes</h3>
                  <div className="flex items-center gap-2">
                    <button
                      ref={filterButtonRef}
                      onClick={() => setShowFilterPopup(!showFilterPopup)}
                      className={`p-1.5 rounded-md transition-colors ${
                        (filterOptions.qualities.length > 0 || filterOptions.skills.length > 0 || filterOptions.showReviewed !== null || sortType !== 'default')
                          ? 'bg-blue-100 text-blue-600 hover:bg-blue-200'
                          : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
                      }`}
                      title="Filter & Sort"
                    >
                      <FunnelIcon className="w-4 h-4" />
                    </button>
                    <span className={`text-xs ${filteredEpisodes.length < episodeList.length ? 'text-blue-600 font-medium' : 'text-gray-500'}`}>
                      {filteredEpisodes.length} / {episodeList.length}
                    </span>
                  </div>
                </div>

                <div className="space-y-0.5">
                  {filteredEpisodes.length === 0 && episodeList.length > 0 ? (
                    <div className="text-center py-4 text-gray-500 text-sm">
                      <p>No episodes match the current filters</p>
                      <button
                        onClick={() => {
                          setFilterOptions({ qualities: [], skills: [], models: [], showReviewed: null });
                          setSortType('default');
                        }}
                        className="mt-2 text-blue-600 hover:text-blue-800 text-xs"
                      >
                        Clear filters
                      </button>
                    </div>
                  ) : (
                    filteredEpisodes.map((episodeId) => {
                    const episodeData = episodesMetadata[episodeId.toString()];
                    const allEpisodeData = allEpisodesData.find(ep => ep.episode_index === episodeId);
                    const currentEpisodeData = getCurrentEpisodeData(episodeId.toString());
                    const isReviewed = allEpisodeData?.reviewer || episodeData?.episode_info?.meta_obj?.reviewer;
                    const isModified = !!modifiedEpisodes[episodeId.toString()];
                    const quality = currentEpisodeData?.quality || allEpisodeData?.quality || 'N/A';

                    // Get quality abbreviation and color
                    const getQualityInfo = (q: string) => {
                      switch (q) {
                        case 'smooth': return { abbr: 'S', color: 'bg-green-100 text-green-700', tooltip: 'Smooth' };
                        case 'corrected': return { abbr: 'C', color: 'bg-yellow-100 text-yellow-700', tooltip: 'Corrected' };
                        case 'fail': return { abbr: 'F', color: 'bg-red-100 text-red-700', tooltip: 'Failed' };
                        case 'abort': return { abbr: 'A', color: 'bg-purple-100 text-purple-700', tooltip: 'Aborted' };
                        case 'N/A':
                        default: return { abbr: 'U', color: 'bg-gray-100 text-gray-600', tooltip: 'Unlabelled' };
                      }
                    };

                    const qualityInfo = getQualityInfo(quality);

                    return (
                      <button
                        key={episodeId}
                        onClick={() => handleEpisodeClick(episodeId)}
                        className={`w-full flex items-center justify-between p-2 rounded text-left hover:bg-gray-50 text-sm group ${
                          selectedEpisode?.episode_id === episodeId.toString()
                            ? 'bg-blue-50 border border-blue-200'
                            : isModified
                            ? 'bg-orange-50 border border-orange-200'
                            : 'border border-transparent'
                        }`}
                      >
                        <div className="flex items-center gap-2 flex-1 min-w-0">
                          {/* Review Status Icon */}
                          <div className="relative group/tooltip flex-shrink-0">
                            {allEpisodesLoading ? (
                              <div className="w-4 h-4 bg-gray-200 rounded-full animate-pulse" />
                            ) : isReviewed ? (
                              <CheckCircleIcon className="w-4 h-4 text-green-600" />
                            ) : (
                              <ExclamationCircleIcon className="w-4 h-4 text-amber-500" />
                            )}
                            <div className="absolute z-50 invisible group-hover/tooltip:visible bg-gray-900 text-white text-xs rounded py-1 px-2 left-0 bottom-6 whitespace-nowrap">
                              {isReviewed ? 'Reviewed' : 'Not Reviewed'}
                              <div className="absolute w-2 h-2 bg-gray-900 transform rotate-45 -bottom-1 left-2"></div>
                            </div>
                          </div>

                          {/* Quality Badge (Compact) */}
                          {!allEpisodesLoading && quality && (
                            <div className="relative group/quality">
                              <span className={`text-xs w-5 h-5 flex items-center justify-center rounded-full font-bold ${qualityInfo.color}`}>
                                {qualityInfo.abbr}
                              </span>
                              <div className="absolute z-50 invisible group-hover/quality:visible bg-gray-900 text-white text-xs rounded py-1 px-2 left-0 bottom-6 whitespace-nowrap">
                                {qualityInfo.tooltip}
                                <div className="absolute w-2 h-2 bg-gray-900 transform rotate-45 -bottom-1 left-2"></div>
                              </div>
                            </div>
                          )}

                          {/* Episode Name */}
                          <span className="font-medium truncate">Episode {episodeId}</span>
                        </div>

                        {/* Modified Indicator */}
                        {isModified && (
                          <div className="w-3 h-3 bg-orange-400 rounded-full animate-pulse flex-shrink-0" />
                        )}
                      </button>
                    );
                  }))
                  }
                </div>
              </div>
            </div>
          </ResponsiveSidebar>

          {/* Main Content */}
          <div className={`flex-1 ${isReviewMode ? 'bg-orange-50 border border-orange-200' : 'bg-white'} rounded-lg shadow-sm overflow-auto flex flex-col`}>
            {episodeLoading ? (
              <div className="flex items-center justify-center h-32">
                <div className="text-gray-500 text-sm">Loading episode...</div>
              </div>
            ) : selectedEpisode ? (
              <>
                <div className="flex-1 overflow-auto flex flex-col relative">
                  {/* Episode Header Bar */}
                  <div className="bg-gradient-to-r from-gray-50 to-gray-100 border-b border-gray-200 px-4 py-3 sticky top-0 z-10">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-3">
                        <h2 className="text-lg font-bold text-gray-900">
                          Episode {selectedEpisode.episode_id}
                        </h2>

                        {/* Quick Info Pills */}
                        {selectedEpisode.episode_info?.meta_obj && (
                          <div className="flex items-center gap-2">
                            {/* Quality Selector in Review Mode, otherwise just display */}
                            {isReviewMode ? (
                              <CustomSelector
                                value={getCurrentEpisodeData(selectedEpisode.episode_id)?.quality || selectedEpisode.episode_info.meta_obj.quality || 'N/A'}
                                onChange={(value) => handleQualityChange(selectedEpisode.episode_id, value as EpisodeQuality)}
                                options={qualityOptions}
                                label="Quality"
                                isModified={!!modifiedEpisodes[selectedEpisode.episode_id]}
                                width="w-36"
                              />
                            ) : (
                              <span className={`text-xs px-2 py-1 rounded-full font-medium ${
                                getCurrentEpisodeData(selectedEpisode.episode_id)?.quality === 'smooth'
                                  ? 'bg-green-100 text-green-700'
                                  : getCurrentEpisodeData(selectedEpisode.episode_id)?.quality === 'fail'
                                  ? 'bg-red-100 text-red-700'
                                  : getCurrentEpisodeData(selectedEpisode.episode_id)?.quality === 'corrected'
                                  ? 'bg-yellow-100 text-yellow-700'
                                  : 'bg-gray-100 text-gray-700'
                              }`}>
                                {getCurrentEpisodeData(selectedEpisode.episode_id)?.quality || selectedEpisode.episode_info.meta_obj.quality}
                              </span>
                            )}
                            <span className="text-xs px-2 py-1 rounded-full bg-blue-100 text-blue-700 font-medium">
                              {selectedEpisode.episode_info.meta_obj.length} frames
                            </span>
                            {selectedEpisode.episode_info.meta_obj.tasks.length > 0 && (
                              <span className="text-xs px-2 py-1 rounded-full bg-blue-100 text-blue-700 font-medium">
                                {selectedEpisode.episode_info.meta_obj.tasks[0]}
                              </span>
                            )}
                          </div>
                        )}
                      </div>

                      <div className="flex items-center gap-2">
                        {/* Review Status */}
                        {(selectedEpisode.episode_info?.meta_obj?.reviewer || modifiedEpisodes[selectedEpisode.episode_id]?.reviewer) ? (
                          <div className="flex items-center gap-2 text-sm">
                            <svg className="w-4 h-4 text-green-600" fill="currentColor" viewBox="0 0 20 20">
                              <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clipRule="evenodd" />
                            </svg>
                            <span className="text-green-700 font-medium">Reviewed</span>
                            <span className="text-gray-500">by {modifiedEpisodes[selectedEpisode.episode_id]?.reviewer || selectedEpisode.episode_info?.meta_obj?.reviewer}</span>
                          </div>
                        ) : (
                          <div className="flex items-center gap-2 text-sm">
                            <div className="flex items-center gap-1">
                              <svg className="w-4 h-4 text-amber-500" fill="currentColor" viewBox="0 0 20 20">
                                <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7 4a1 1 0 11-2 0 1 1 0 012 0zm-1-9a1 1 0 00-1 1v4a1 1 0 102 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
                              </svg>
                              <span className="text-amber-600 font-medium">Pending Review</span>
                            </div>
                            {/* Mark as Reviewed Button - Only show in review mode with no modifications for this episode */}
                            {isReviewMode && !modifiedEpisodes[selectedEpisode.episode_id] && (
                              <button
                                onClick={handleMarkEpisodeAsReviewed}
                                className="flex items-center gap-1 px-2 py-1 text-xs rounded-md border transition-colors bg-green-100 border-green-300 text-green-800 hover:bg-green-200"
                                title="Mark this episode as reviewed and go to next"
                              >
                                <CheckCircleIcon className="w-3 h-3" />
                                <span className="font-medium">Mark Reviewed</span>
                              </button>
                            )}
                          </div>
                        )}

                        {/* Expand/Collapse Button */}
                        <motion.button
                          onClick={() => setIsDetailsExpanded(!isDetailsExpanded)}
                          className={`ml-2 p-2 rounded-lg transition-colors ${
                            isDetailsExpanded
                              ? 'bg-blue-500 text-white hover:bg-blue-600'
                              : 'bg-gray-200 text-gray-700 hover:bg-gray-300'
                          }`}
                          title={isDetailsExpanded ? 'Hide Details' : 'Show Details'}
                          whileHover={{ scale: 1.05 }}
                          whileTap={{ scale: 0.95 }}
                        >
                          <motion.div
                            animate={{ rotate: isDetailsExpanded ? 180 : 0 }}
                            transition={{ duration: 0.3 }}
                          >
                            <InformationCircleIcon
                              className="w-5 h-5"
                            />
                          </motion.div>
                        </motion.button>
                      </div>
                    </div>
                  </div>

                  {/* Expanded Details - seamlessly merged with title bar */}
                  <AnimatePresence>
                    {isDetailsExpanded && (
                      <>
                        {/* Frosted glass overlay for content area only */}
                        <motion.div
                          initial={{ opacity: 0 }}
                          animate={{ opacity: 1 }}
                          exit={{ opacity: 0 }}
                          transition={{ duration: 0.2 }}
                          className="absolute inset-0 z-10"
                          style={{
                            top: '3.5rem',
                            backdropFilter: 'blur(8px)',
                            WebkitBackdropFilter: 'blur(8px)',
                            backgroundColor: 'rgba(0, 0, 0, 0.15)'
                          }}
                          onClick={() => setIsDetailsExpanded(false)}
                        />

                        {/* Animated Details panel */}
                        <motion.div
                          initial={{ height: 0, opacity: 0 }}
                          animate={{ height: 'auto', opacity: 1 }}
                          exit={{ height: 0, opacity: 0 }}
                          transition={{
                            height: { duration: 0.3, ease: 'easeInOut' },
                            opacity: { duration: 0.2 }
                          }}
                          className="absolute top-14 left-0 right-0 z-20 bg-gradient-to-b from-gray-100 to-gray-50 border-b border-gray-200 shadow-lg overflow-hidden"
                        >
                          <motion.div
                            initial={{ y: -20 }}
                            animate={{ y: 0 }}
                            exit={{ y: -20 }}
                            transition={{ duration: 0.3, ease: 'easeOut' }}
                            className="px-4 pb-4 max-h-[calc(100vh-10rem)] overflow-auto"
                          >
                        {selectedEpisode.episode_info?.meta_obj ? (
                          <div className="space-y-3 pt-3">
                            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-x-6 gap-y-3 text-sm">
                                <div>
                                  <span className="text-gray-600 text-xs uppercase tracking-wider">Episode Index</span>
                                  <div className="font-medium mt-0.5">{selectedEpisode.episode_info.meta_obj.episode_index}</div>
                                </div>
                                <div>
                                  <span className="text-gray-600 text-xs uppercase tracking-wider">Length</span>
                                  <div className="font-medium mt-0.5">{selectedEpisode.episode_info.meta_obj.length} frames</div>
                                </div>
                                <div>
                                  <span className="text-gray-600 text-xs uppercase tracking-wider">Quality</span>
                                  <div className={`font-medium mt-0.5 inline-block px-2 py-0.5 rounded text-xs ${
                                    selectedEpisode.episode_info.meta_obj.quality === 'smooth'
                                      ? 'bg-green-100 text-green-800'
                                      : selectedEpisode.episode_info.meta_obj.quality === 'fail'
                                      ? 'bg-red-100 text-red-800'
                                      : selectedEpisode.episode_info.meta_obj.quality === 'corrected'
                                      ? 'bg-yellow-100 text-yellow-800'
                                      : 'bg-gray-100 text-gray-800'
                                  }`}>
                                    {selectedEpisode.episode_info.meta_obj.quality}
                                  </div>
                                </div>
                                <div>
                                  <span className="text-gray-600 text-xs uppercase tracking-wider">Collector</span>
                                  <div className="font-medium mt-0.5">{selectedEpisode.episode_info.meta_obj.collector_name}</div>
                                </div>
                                <div className="md:col-span-2">
                                  <span className="text-gray-600 text-xs uppercase tracking-wider">Collection Time</span>
                                  <div className="font-medium mt-0.5">
                                    {new Date(selectedEpisode.episode_info.meta_obj.collection_time).toLocaleString()}
                                  </div>
                                </div>
                              </div>
                              <div>
                                <span className="text-gray-600 text-xs uppercase tracking-wider">Tasks</span>
                                <div className="mt-1 flex flex-wrap gap-1">
                                  {selectedEpisode.episode_info.meta_obj.tasks.map((task, index) => (
                                    <span
                                      key={index}
                                      className="bg-blue-100 text-blue-800 px-2 py-1 rounded text-xs font-medium"
                                    >
                                      {task}
                                    </span>
                                  ))}
                                </div>
                              </div>
                              {selectedEpisode.episode_info.meta_obj.start_end && (
                                <div>
                                  <span className="text-gray-600 text-xs uppercase tracking-wider">Frame Range</span>
                                  <div className="mt-1">
                                    <div className="flex items-center gap-3">
                                      <div className="flex-1">
                                        <div className="relative h-3 bg-gray-200 rounded-full overflow-hidden">
                                          {/* Total video length background */}
                                          <div className="absolute inset-0 bg-gray-300 rounded-full" />

                                          {(() => {
                                            const currentEpisodeData = getCurrentEpisodeData(selectedEpisode.episode_id);
                                            const displayStartFrame = currentEpisodeData?.start_end?.start_frame ?? selectedEpisode.episode_info.meta_obj.start_end.start_frame;
                                            const displayEndFrame = currentEpisodeData?.start_end?.end_frame ?? selectedEpisode.episode_info.meta_obj.start_end.end_frame;
                                            const isModified = modifiedEpisodes[selectedEpisode.episode_id];

                                            return (
                                              <>
                                                {/* Original range (if modified) */}
                                                {isModified && (
                                                  <div
                                                    className="absolute top-0 bottom-0 bg-gray-400 opacity-50 rounded-full"
                                                    style={{
                                                      left: `${(selectedEpisode.episode_info.meta_obj.start_end.start_frame / totalFrames) * 100}%`,
                                                      width: `${((selectedEpisode.episode_info.meta_obj.start_end.end_frame - selectedEpisode.episode_info.meta_obj.start_end.start_frame + 1) / totalFrames) * 100}%`
                                                    }}
                                                  />
                                                )}

                                                {/* Current range highlight */}
                                                <div
                                                  className={`absolute top-0 bottom-0 rounded-full ${isModified ? 'bg-orange-400' : 'bg-blue-400'}`}
                                                  style={{
                                                    left: `${(displayStartFrame / totalFrames) * 100}%`,
                                                    width: `${((displayEndFrame - displayStartFrame + 1) / totalFrames) * 100}%`
                                                  }}
                                                />

                                                {/* Start marker */}
                                                <div
                                                  className={`absolute top-0 bottom-0 w-1 rounded-full ${isModified ? 'bg-orange-700' : 'bg-green-600'}`}
                                                  style={{
                                                    left: `${(displayStartFrame / totalFrames) * 100}%`
                                                  }}
                                                />

                                                {/* End marker */}
                                                <div
                                                  className={`absolute top-0 bottom-0 w-1 rounded-full ${isModified ? 'bg-orange-700' : 'bg-orange-600'}`}
                                                  style={{
                                                    left: `${(displayEndFrame / totalFrames) * 100}%`
                                                  }}
                                                />
                                              </>
                                            );
                                          })()}
                                        </div>
                                      </div>

                                      <div className="text-xs text-gray-600 whitespace-nowrap">
                                        {(() => {
                                          const currentEpisodeData = getCurrentEpisodeData(selectedEpisode.episode_id);
                                          const displayStartFrame = currentEpisodeData?.start_end?.start_frame ?? selectedEpisode.episode_info.meta_obj.start_end.start_frame;
                                          const displayEndFrame = currentEpisodeData?.start_end?.end_frame ?? selectedEpisode.episode_info.meta_obj.start_end.end_frame;
                                          const isModified = modifiedEpisodes[selectedEpisode.episode_id];

                                          return (
                                            <div>
                                              <div className={isModified ? 'text-orange-700 font-medium' : ''}>
                                                {displayStartFrame} - {displayEndFrame}
                                                {isModified && <span className="ml-1 text-orange-600">*</span>}
                                              </div>
                                              <div className="text-xs text-gray-500">
                                                ({displayEndFrame - displayStartFrame + 1} / {totalFrames} frames)
                                              </div>
                                            </div>
                                          );
                                        })()}
                                      </div>
                                    </div>
                                  </div>
                                </div>
                              )}
                              {selectedEpisode.episode_info.meta_obj.reviewer && (
                                <div className="border-t pt-2">
                                  <div className="flex items-center gap-4">
                                    <div>
                                      <span className="text-gray-500 text-xs">Reviewed by:</span>
                                      <span className="font-medium ml-2 text-xs bg-green-100 text-green-800 px-2 py-1 rounded">
                                        {selectedEpisode.episode_info.meta_obj.reviewer}
                                      </span>
                                    </div>
                                    {selectedEpisode.episode_info.meta_obj.reviewer_timestamp && (
                                      <div>
                                        <span className="text-gray-500 text-xs">Review Time:</span>
                                        <span className="font-medium ml-2 text-xs">
                                          {new Date(selectedEpisode.episode_info.meta_obj.reviewer_timestamp).toLocaleString()}
                                        </span>
                                      </div>
                                    )}
                                  </div>
                                </div>
                              )}
                              {selectedEpisode.episode_info.meta_obj.frame_labels && (
                                <div className="border-t pt-2">
                                  <span className="text-gray-500 text-xs">Frame Labels:</span>
                                  <div className="mt-1 bg-blue-50 rounded p-2">
                                    <div className="space-y-1">
                                      <div>
                                        <span className="text-xs text-gray-600">Skills:</span>
                                        <div className="flex flex-wrap gap-1 mt-1">
                                          {selectedEpisode.episode_info.meta_obj.frame_labels.skill.skill_sequence.map((skill, idx) => (
                                            <span key={idx} className="text-xs bg-blue-100 text-blue-800 px-2 py-0.5 rounded">
                                              {skill}
                                            </span>
                                          ))}
                                        </div>
                                      </div>
                                      <div>
                                        <span className="text-xs text-gray-600">Quality:</span>
                                        <div className="flex flex-wrap gap-1 mt-1">
                                          {selectedEpisode.episode_info.meta_obj.frame_labels.skill.skill_quality.map((quality, idx) => (
                                            <span key={idx} className={`text-xs px-2 py-0.5 rounded ${
                                              quality === 'success' ? 'bg-green-100 text-green-800' :
                                              quality === 'fail' ? 'bg-red-100 text-red-800' :
                                              'bg-gray-100 text-gray-800'
                                            }`}>
                                              {quality}
                                            </span>
                                          ))}
                                        </div>
                                      </div>
                                      {selectedEpisode.episode_info.meta_obj.frame_labels.skill.breakpoints.length > 0 && (
                                        <div>
                                          <span className="text-xs text-gray-600">Breakpoints:</span>
                                          <span className="ml-2 text-xs font-mono">
                                            [{selectedEpisode.episode_info.meta_obj.frame_labels.skill.breakpoints.join(', ')}]
                                          </span>
                                        </div>
                                      )}
                                    </div>
                                  </div>
                                </div>
                              )}
                          </div>
                        ) : (
                          <div className="pt-3 pb-2">
                            <pre className="text-xs text-gray-600 whitespace-pre-wrap overflow-auto">
                              {JSON.stringify(selectedEpisode.episode_info?.meta, null, 2)}
                            </pre>
                          </div>
                        )}
                          </motion.div>
                        </motion.div>
                      </>
                    )}
                  </AnimatePresence>

                  {/* Episode Content */}
                  <div className="flex-1 p-3 overflow-auto">
                    {selectedEpisode.exists ? (
                      <div className="space-y-3">
                        {/* Video Frames */}
                        {selectedEpisode.episode_info?.videos_path &&
                         Object.keys(selectedEpisode.episode_info.videos_path).length > 0 && (
                          <div>
                            <h3 className="font-medium text-gray-900 mb-2 text-sm">Video Frames</h3>
                            <div className="grid grid-cols-3 gap-3">
                              {Object.entries(selectedEpisode.episode_info.videos_path).map(([key, path]) => (
                                <div key={key} className="bg-gray-50 rounded p-2">
                                  <div className="flex items-center justify-between mb-2">
                                    <span className="font-medium text-gray-700 text-xs truncate">{key}</span>
                                    <a
                                      href={getVideoUrl(key)}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                      className="text-blue-600 hover:text-blue-800 text-xs ml-1"
                                    >
                                      Full
                                    </a>
                                  </div>
                                  <div className="relative w-full">
                                    <NextVideoPlayer
                                      ref={videoRefs[key]}
                                      src={getVideoUrl(key)}
                                      className="w-full h-auto rounded"
                                      onLoadedData={(video) => {
                                        if (video.duration > 0 && totalFrames > 0) {
                                          const absoluteFrame = effectiveStartFrame + currentFrame;
                                          const frameTime = (absoluteFrame / totalFrames) * video.duration;
                                          video.currentTime = frameTime;
                                        }
                                        // Apply persisted playback speed
                                        try {
                                          video.playbackRate = playbackRate;
                                        } catch {}
                                      }}
                                    />
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Parquet Data Visualization */}
                        {selectedEpisode.episode_info?.parquet_path && (
                          <div>
                            <div className="flex items-center justify-between mb-2">
                              <h3 className="font-medium text-gray-900 text-sm">Data Visualization</h3>
                              <a
                                href={apiClient.getParquetStreamUrlWithDataset(datasetPath, selectedEpisode.episode_info.parquet_path)}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="text-blue-600 hover:text-blue-800 text-xs"
                              >
                                Download Raw
                              </a>
                            </div>
                            <ParquetDataVisualization
                              url={apiClient.getParquetStreamUrlWithDataset(datasetPath, selectedEpisode.episode_info.parquet_path)}
                              currentFrame={currentFrame}
                              totalFrames={isReviewMode ? totalFrames : effectiveFrameCount}
                              effectiveStartFrame={isReviewMode ? (modifiedStartFrame ?? effectiveStartFrame) : effectiveStartFrame}
                              effectiveEndFrame={isReviewMode ? (modifiedEndFrame ?? effectiveEndFrame) : effectiveEndFrame}
                              onFrameChange={handleFrameChange}
                              datasetInfo={dataset.dataset_info}
                            />
                          </div>
                        )}
                      </div>
                    ) : (
                      <div className="text-red-600 text-sm">
                        Error: {selectedEpisode.error}
                      </div>
                    )}
                  </div>
                </div>

                {/* Unified Timeline Control */}
                {effectiveFrameCount > 0 && (
                  <UnifiedTimelineControl
                    // Playback props
                    currentFrame={currentFrame}
                    totalFrames={totalFrames}
                    effectiveFrameCount={effectiveFrameCount}
                    isPlaying={isPlaying}
                    playbackRate={playbackRate}
                    onPlayPause={togglePlayPause}
                    onFrameChange={handleFrameChange}
                    onNextFrame={goToNextFrame}
                    onPreviousFrame={goToPreviousFrame}
                    onPlaybackRateChange={handlePlaybackRateChange}

                    // Timeline props
                    startFrame={modifiedStartFrame ?? effectiveStartFrame}
                    endFrame={modifiedEndFrame ?? effectiveEndFrame}
                    effectiveStartFrame={effectiveStartFrame}
                    effectiveEndFrame={effectiveEndFrame}
                    onRangeChange={(start, end) => handleFrameRangeChange(selectedEpisode.episode_id, start, end)}

                    // Review mode props
                    isReviewMode={isReviewMode}
                    episodeId={selectedEpisode.episode_id}

                    // Skill visualization props
                    frameLabels={getCurrentEpisodeData(selectedEpisode.episode_id)?.frame_labels || selectedEpisode?.episode_info?.meta_obj?.frame_labels}
                    onSkillQualityChange={(skillIndex, quality) => handleSkillQualityChange(selectedEpisode.episode_id, skillIndex, quality)}
                    modifiedSkillQualities={modifiedSkillQualities[selectedEpisode.episode_id] || {}}

                    // Segment props
                    segments={modifiedSegments[selectedEpisode.episode_id] || getCurrentEpisodeData(selectedEpisode.episode_id)?.segments || {}}
                    onSegmentsChange={(segments) => handleSegmentsChange(selectedEpisode.episode_id, segments)}
                  />
                )}
              </>
            ) : (
              <div className="flex items-center justify-center h-32">
                <div className="text-gray-500 text-sm">Select an episode to view details</div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Dataset Overview Overlay */}
      {dataset?.dataset_info && (
        <DatasetOverviewOverlay
          isOpen={showOverview}
          onClose={() => setShowOverview(false)}
          datasetInfo={dataset.dataset_info}
          datasetPath={datasetPath}
        />
      )}


      {/* History Modal */}
      <HistoryModal
        isOpen={showHistory}
        onClose={() => setShowHistory(false)}
        datasetPath={datasetPath}
      />

      {/* Inspection Panel */}
      <InspectionPanel
        isOpen={showInspection}
        onClose={() => setShowInspection(false)}
        datasetPath={datasetPath}
      />

      {/* Review Changes Modal */}
      <ReviewChangesModal
        isOpen={showReviewModal}
        onClose={() => setShowReviewModal(false)}
        modifiedEpisodes={modifiedEpisodes}
        originalEpisodes={allEpisodesData}
        onCommit={handleCommitChanges}
        onDiscard={handleDiscardChanges}
        onRevertEpisode={handleRevertEpisode}
        isCommitting={isCommitting}
      />

      {/* Filter/Sort Popup */}
      <FilterSortPopup
        isOpen={showFilterPopup}
        onClose={() => setShowFilterPopup(false)}
        onFilterChange={setFilterOptions}
        onSortChange={setSortType}
        availableSkills={availableSkills()}
        availableModels={availableModels()}
        isReviewMode={isReviewMode}
        anchorRef={filterButtonRef}
      />

      {/* Keyboard Shortcuts Bar */}
      <KeyboardShortcutsBar
        shortcuts={shortcuts}
        isReviewMode={isReviewMode}
      />

      {/* Keyboard Help Dialog */}
      {showKeyboardHelp && (
        <div
          className="fixed inset-0 bg-black bg-opacity-50 z-50 flex items-center justify-center"
          onClick={() => setShowKeyboardHelp(false)}
        >
          <div className="bg-white rounded-lg p-6 max-w-2xl max-h-[80vh] overflow-auto" onClick={(e) => e.stopPropagation()}>
            <h2 className="text-xl font-semibold mb-4">Keyboard Shortcuts</h2>
            <button
              onClick={() => setShowKeyboardHelp(false)}
              className="absolute top-4 right-4 text-gray-400 hover:text-gray-600"
            >
              ✕
            </button>
            {/* Help content will be handled by KeyboardShortcutsBar component */}
          </div>
        </div>
      )}
    </div>
  );
}
