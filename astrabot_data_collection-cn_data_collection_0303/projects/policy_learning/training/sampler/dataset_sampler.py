"""
Author: zhexin.shen jefferyshen1015@gmail.com
Date: 2025-03-24 10:34:18
LastEditors: zhexin.shen jefferyshen1015@gmail.com
LastEditTime: 2025-03-24 14:21:41
FilePath: /code/policy_learning_pipline/robot_learning/dataset/dataset_sampler.py
Description:
TODO: this need some refactorizations.
"""

# import json
import time
import torch
import random
import logging
import datasets
from typing import List
from policy_learning.dataset.lerobot_dataset_training import LeRobotSingleDataset


class EpisodeMetaSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        dataset: LeRobotSingleDataset,
        episode_meta_key: str,
        episode_meta_values: List[int | str],
        shuffle: bool = True,
    ):
        """
        Sample the dataset based on episodes.jsonl meta information.
        This is an episode-level sampler, assuming the episode info shared across the frames.

        Args:
            dataset: LeRobotSingleDataset instance
            episode_meta_key: key in episodes.jsonl that defines the meta information, e.g. "task"
            episode_meta_value: value of the meta information to sample.
        """
        self.valid_indices = []
        for local_idx, ep_idx in enumerate(dataset.episodes):
            this_episode_meta_value = dataset.meta.episodes[ep_idx][episode_meta_key]
            if this_episode_meta_value in episode_meta_values:
                self.valid_indices.extend(
                    list(
                        range(
                            dataset.episode_data_index["from"][local_idx],
                            dataset.episode_data_index["to"][local_idx],
                        )
                    )
                )
                # self.valid_indices.extend(valid_indices)
        # print(self.valid_indices)
        print(
            f"Found {len(self.valid_indices)} frames with {episode_meta_key} = {episode_meta_values}"
        )
        self.shuffle = shuffle
        self.epoch = 0

    def __iter__(self):
        # Return iterator over valid indices
        indices = self.valid_indices.copy()
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.epoch)
            indices = [
                indices[i] for i in torch.randperm(len(indices), generator=generator)
            ]
            self.epoch += 1
        return iter(indices)


class EpisodeIndexSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        dataset: LeRobotSingleDataset,
        episode_id: str,
        episode_value: int,
        termination_value: int,
    ):
        """
        Sampler that iterates over frames with specific value on episode level.
        This sampler is used for specific termination values sampling with all the episodes.

        Args:
            dataset: L e R o bo t Si n g le D a ta set instance
            termination_value: Which termination value to sample (0 or 1)
        """
        self.valid_indices = []
        if isinstance(termination_value, int):
            termination_value = [termination_value]
        for ep_idx in range(dataset.num_episodes):
            # Get the episode data file path
            parquet_path = dataset.root / dataset.meta.get_data_file_path(ep_idx)
            # Load the episode data
            episode_data = datasets.Dataset.from_parquet(str(parquet_path))
            from_idx = dataset.episode_data_index["from"][ep_idx]
            episode_values_in_episode = episode_data[episode_id]
            # Find indices where termination value matches
            valid_indices = [
                i + from_idx
                for i, term in enumerate(episode_values_in_episode)
                if term in episode_value
            ]
            self.valid_indices.extend(valid_indices)
        # print(self.valid_indices)
        print(
            f"Found {len(self.valid_indices)} frames with episode value {episode_value}"
        )

    def __iter__(self):
        # Return iterator over valid indices
        return iter(self.valid_indices)

    def __len__(self):
        # Return number of frames with specified termination value
        return len(self.valid_indices)


class FrameSamplerByRate(torch.utils.data.Sampler):
    def __init__(
        self,
        dataset: LeRobotSingleDataset,
        filter_index: str,
        filter_value: int,
        rate: float = 0.1,
    ):
        """
        Sample the frame based on frame index on frame level.
        The rate is the ratio of the number of frames with refined = 0 to the total number of frames.
        """
        self.refined_indices = []
        self.original_indices = []
        self.rate = rate
        random.seed(int(time.time()))
        for id, ep_idx in enumerate(dataset.episodes):
            parquet_path = dataset.root / dataset.meta.get_data_file_path(ep_idx)
            episode_data = datasets.Dataset.from_parquet(str(parquet_path))
            filter_values_in_episode = episode_data[filter_index]
            from_idx = dataset.episode_data_index["from"][id]
            for i, filter_value in enumerate(filter_values_in_episode):
                if filter_value == 1:
                    self.refined_indices.append(int(i + from_idx))
                else:
                    self.original_indices.append(int(i + from_idx))
        print(
            f"Found {len(self.refined_indices)} frames with {filter_index} = {filter_value} with rate {rate}"
        )

    def __iter__(self):
        if len(self.refined_indices) > 0:
            random.shuffle(self.refined_indices)
            RI = self.refined_indices
        else:
            RI = []
        if len(self.original_indices) > 0:
            print(len(self.original_indices))
            random.shuffle(self.original_indices)
            OI = self.original_indices[0 : int(len(self.original_indices) * self.rate)]
        else:
            OI = []
        assert len(RI) + len(OI) > 0, "No frames to sample"
        return iter(RI + OI)

    def __len__(self):
        return len(self.refined_indices) + len(self.original_indices)


class EpisodeLabeledSegmentSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        dataset: LeRobotSingleDataset,
        label_key: str,
        load_segments: list[tuple[int, int]] | int,
        shuffle: bool = True,
    ):
        """
        Split the dataset depending on the label key define in episodes.jsonl
        under key `label_key` as a list of split_index.

        For example, "breakpoints": [100, 500] means the dataset in split into 3 parts:
        the first part is from 0 to 100, the second part is from 100 to 500,
        and the third part is from 500 to the end of the dataset.
        The sampler will sample the data from the part specified by `load_segments`.

        Args:
            dataset: LeRobotDataset instance
            label_key: key in episodes.jsonl that defines the label
            load_segments: list of segments to sample from
            shuffle: whether to shuffle the indices
        """
        loaded_episodes = dataset.episodes
        episode_data_index = dataset.episode_data_index

        episode_metas = dataset.meta.episodes
        sampled_indices = []
        for idx, episode_idx in enumerate(loaded_episodes):
            # idx is the order of episodes in the loaded dataset,
            # while episode_idx actual episode index in the dataset.
            from_idx = episode_data_index["from"][idx]
            to_idx = episode_data_index["to"][idx]
            segments_indices = episode_metas[episode_idx][label_key]
            segments_indices_extended = (
                [0] + segments_indices + [to_idx - from_idx]
            )  # local index checkpoints
            start_idx = from_idx + segments_indices_extended[load_segments[0]]
            end_idx = from_idx + segments_indices_extended[load_segments[-1] + 1]
            sampled_indices.extend(list(range(start_idx, end_idx)))
        self.sampled_indices = sampled_indices
        self.epoch = 0
        self.shuffle = shuffle

    def __iter__(self):
        # Return iterator over valid indices
        indices = self.sampled_indices.copy()
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.epoch)
            indices = [
                indices[i] for i in torch.randperm(len(indices), generator=generator)
            ]
            self.epoch += 1
        return iter(indices)

    def __len__(self):
        # Return number of frames with specified termination value
        return len(self.sampled_indices)


class EpisodeInterConsecutiveSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        episode_data_index: dict,
        # episode_indices_to_use: Union[list, None] = None,
        shuffle_episodes: bool = False,
        shuffle_frames: bool = False,
        drop_n_first_frames: int = 0,
        drop_n_last_frames: int = 0,
    ):
        """A sampler for dataloader that:
        - make all frames from one episode to be consecutively sampled.
        - shuffle the sampling order of episodes and the order of inter-episode frames
        - this facilitates video frame caching while consuming a reasonable amount of memory.
        - Boundary frames dropping if needed.

        Args:
            episode_data_index: Dictionary with keys 'from' and 'to' containing the start and end indices of each episode.
            drop_n_first_frames: Number of frames to drop from the start of each episode.
            drop_n_last_frames: Number of frames to drop from the end of each episode.
            shuffle: Whether to shuffle the indices.

        """
        indices = []
        num_indices = 0
        for _, (start_index, end_index) in enumerate(
            zip(episode_data_index["from"], episode_data_index["to"], strict=True)
        ):
            # if episode_indices_to_use is None or episode_idx in episode_indices_to_use:
            indices.append(
                list(
                    range(
                        start_index.item() + drop_n_first_frames,
                        end_index.item() - drop_n_last_frames,
                    )
                )
            )
            num_indices += len(indices[-1])
        self.indices = indices
        self.shuffle_episodes = shuffle_episodes
        self.shuffle_frames = shuffle_frames
        self.num_indices = num_indices
        # if shuffle:
        #     self.shuffle_frames = True
        #     self.shuffle_episodes = True

    def __iter__(self):
        if self.shuffle_episodes:
            for i in torch.randperm(len(self.indices)):
                if self.shuffle_frames:
                    for j in torch.randperm(len(self.indices[i])):
                        # print("Sample:", self.indices[i][j])
                        yield self.indices[i][j]
                else:
                    for j in range(len(self.indices[i])):
                        yield self.indices[i][j]
        else:
            for i in range(len(self.indices)):
                if self.shuffle_frames:
                    for j in torch.randperm(len(self.indices[i])):
                        yield self.indices[i][j]
                else:
                    for j in range(len(self.indices[i])):
                        yield self.indices[i][j]

    def __len__(self) -> int:
        return self.num_indices


class TaskLabeledSegmentSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        dataset: LeRobotSingleDataset,
        breakpoint_key: str = "breakpoints",  # Key for breakpoints in episode metadata
        status_key: str = "task_status",  # Key for task statuses in episode metadata
        acceptable_statuses: List[str] = [
            "success"
        ],  # List of statuses to consider as usable
        shuffle: bool = True,
    ):
        """
        Samples frames from segments of episodes where the segment's status is acceptable.

        Example:
            If an episode has: "task_status": ["success", "fail", "success"],
                             "breakpoints": [100, 200],
                             length: 300
            Segments are: 0-100 (success), 101-200 (fail), 201-299 (success).
            If acceptable_statuses=["success"]:
            - Segment 1 (0-100, success): Sampleable range 0 to 100.
            - Segment 2 (101-200, fail): Skipped.
            - Segment 3 (201-299, success): Sampleable range 201 to 299.

        Args:
            dataset: LeRobotSingleDataset instance.
            breakpoint_key: Key in episode metadata for breakpoint lists (e.g., "breakpoints").
            status_key: Key in episode metadata for status lists (e.g., "task_status").
            acceptable_statuses: List of status strings considered usable.
            shuffle: Whether to shuffle the final list of frame indices.
        """
        super().__init__(dataset)  # Call to superclass constructor
        self.dataset = dataset
        self.shuffle = shuffle
        self.epoch = 0
        self.sampled_indices: List[int] = []
        total_segments_skipped_due_to_status = 0

        # Ensure dataset has the necessary attributes
        if not all(
            hasattr(dataset, attr)
            for attr in ["episodes", "meta", "episode_data_index"]
        ) or not hasattr(dataset.meta, "episodes"):
            logging.error(
                "TaskLabeledSegmentSampler: Dataset object is missing required attributes. Cannot initialize."
            )
            return

        loaded_episodes_original_indices = dataset.episodes
        episode_data_index_map = dataset.episode_data_index

        for local_list_idx, original_ep_idx in enumerate(
            loaded_episodes_original_indices
        ):
            ep_meta = next(
                (
                    meta
                    for meta in dataset.meta.episodes
                    if meta["episode_index"] == original_ep_idx
                ),
                None,
            )

            if ep_meta is None:
                logging.warning(
                    f"TaskLabeledSegmentSampler: Metadata for ep_idx {original_ep_idx} not found. Skipping."
                )
                continue

            global_start_of_original_ep_block = episode_data_index_map["from"][
                local_list_idx
            ].item()
            original_ep_length = ep_meta.get("length")
            if original_ep_length is None:
                logging.warning(
                    f"TaskLabeledSegmentSampler: Ep_idx {original_ep_idx} missing 'length'. Skipping."
                )
                continue

            breakpoints_local = ep_meta.get(breakpoint_key, [])
            statuses_local = ep_meta.get(status_key, [])

            if not isinstance(breakpoints_local, list):
                logging.warning(
                    f"TaskLabeledSegmentSampler: Ep_idx {original_ep_idx} '{breakpoint_key}' is not a list. Treating as no breakpoints."
                )
                breakpoints_local = []

            valid_breakpoints = sorted(
                [
                    bp
                    for bp in breakpoints_local
                    if isinstance(bp, int) and 0 <= bp < original_ep_length
                ]
            )
            if len(valid_breakpoints) != len(breakpoints_local):
                logging.debug(
                    f"TaskLabeledSegmentSampler: Ep_idx {original_ep_idx} had invalid/unsorted breakpoints. Original: {breakpoints_local}, Used: {valid_breakpoints}"
                )

            segment_local_starts = [0] + [bp + 1 for bp in valid_breakpoints]
            segment_local_ends = [bp for bp in valid_breakpoints] + [
                original_ep_length - 1
            ]
            num_segments = len(segment_local_starts)

            segment_statuses_aligned: List[str | None] = [None] * num_segments
            if isinstance(statuses_local, list) and len(statuses_local) == num_segments:
                segment_statuses_aligned = statuses_local
            elif isinstance(statuses_local, str) and num_segments == 1:
                segment_statuses_aligned = [statuses_local]
            else:
                logging.warning(
                    f"TaskLabeledSegmentSampler: Ep_idx {original_ep_idx} has mismatched '{status_key}' (len/type: {len(statuses_local) if isinstance(statuses_local, list) else type(statuses_local)}) and {num_segments} segments. Skipping this episode for sampling."
                )
                # breakpoint()
                continue

            for seg_idx in range(num_segments):
                local_seg_start = segment_local_starts[seg_idx]
                local_seg_end = segment_local_ends[seg_idx]
                seg_status = segment_statuses_aligned[seg_idx]

                if local_seg_end < local_seg_start:
                    continue

                if seg_status is not None and seg_status in acceptable_statuses:
                    # Segment is usable by status.
                    # Convert local segment frame indices to global dataset indices
                    glob_seg_start = global_start_of_original_ep_block + local_seg_start
                    glob_seg_end = (
                        global_start_of_original_ep_block + local_seg_end
                    )  # Use full segment end

                    frames_to_add = list(range(glob_seg_start, glob_seg_end + 1))
                    self.sampled_indices.extend(frames_to_add)
                    # logging.debug(f"Ep {original_ep_idx}, Seg {seg_idx} (status {seg_status}): Added {len(frames_to_add)} frames. Global range: [{glob_seg_start}, {glob_seg_end}]")
                else:
                    total_segments_skipped_due_to_status += 1
                    # logging.debug(f"Ep {original_ep_idx}, Seg {seg_idx}: Skipped (status '{seg_status}' not in acceptable_statuses).")

        logging.info(
            f"TaskLabeledSegmentSampler: Sampled {len(self.sampled_indices)} frames total."
        )
        if total_segments_skipped_due_to_status > 0:
            logging.info(
                f"TaskLabeledSegmentSampler: Skipped {total_segments_skipped_due_to_status} segments due to unacceptable status."
            )

    def __iter__(self):
        # Return iterator over valid indices
        indices = self.sampled_indices[:]  # Use a copy
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.epoch)
            perm = torch.randperm(
                len(indices), generator=generator
            ).tolist()  # Ensure it's a list of int
            indices = [indices[i] for i in perm]
            self.epoch += 1
        return iter(indices)

    def __len__(self):
        # Return number of frames with specified termination value
        return len(self.sampled_indices)


class SkillSegmentSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        dataset: LeRobotSingleDataset,
        target_skill_id: str,
        skill_sequence_key: str = "skill_sequence",
        breakpoint_key: str = "breakpoints",
        status_key: str = "task_status",
        acceptable_statuses: List[str] = ["success"],
        shuffle: bool = True,
    ):
        """
        Samples frames from segments of episodes where a specific skill is executed.

        Args:
            dataset: LeRobotSingleDataset instance
            target_skill_id: The specific skill ID to sample (e.g. "xarm_mobile_dual.scoop_food_to_bowl_d7b1471b")
            skill_sequence_key: Key in episode metadata for skill sequence list
            breakpoint_key: Key in episode metadata for breakpoint lists
            status_key: Key in episode metadata for status lists
            acceptable_statuses: List of status strings considered usable
            shuffle: Whether to shuffle the final list of frame indices
        """
        super().__init__(dataset)
        self.dataset = dataset
        self.shuffle = shuffle
        self.epoch = 0
        self.sampled_indices: List[int] = []
        total_segments_found = 0
        total_segments_skipped_due_to_status = 0

        loaded_episodes_original_indices = dataset.episodes
        # print(loaded_episodes_original_indices)
        # breakpoint()
        episode_data_index_map = dataset.episode_data_index
        # print(episode_data_index_map)
        # breakpoint()

        for local_list_idx, original_ep_idx in enumerate(
            loaded_episodes_original_indices
        ):
            ep_meta = next(
                (
                    meta
                    for meta in dataset.meta.episodes
                    if meta["episode_index"] == original_ep_idx
                ),
                None,
            )

            if ep_meta is None:
                logging.warning(
                    f"SkillSegmentSampler: Metadata for ep_idx {original_ep_idx} not found. Skipping."
                )
                continue

            # Get skill sequence and find target skill index
            skill_sequence = ep_meta.get(skill_sequence_key, [])
            if (
                not isinstance(skill_sequence, list)
                or target_skill_id not in skill_sequence
            ):
                continue  # Skip if skill sequence invalid or target skill not found

            skill_idx = skill_sequence.index(target_skill_id)

            # Get corresponding breakpoints
            breakpoints = ep_meta.get(breakpoint_key, [])
            if (
                not isinstance(breakpoints, list)
                or len(breakpoints) != len(skill_sequence) - 1
            ):
                logging.warning(
                    f"SkillSegmentSampler: Ep_idx {original_ep_idx} has mismatched breakpoints. Skipping."
                )
                continue

            # Get status for this skill segment
            statuses = ep_meta.get(status_key, [])
            if isinstance(statuses, list) and len(statuses) > skill_idx:
                if statuses[skill_idx] not in acceptable_statuses:
                    total_segments_skipped_due_to_status += 1
                    continue

            # Calculate segment boundaries
            global_start_of_ep = episode_data_index_map["from"][local_list_idx].item()
            segment_start = breakpoints[skill_idx - 1] if skill_idx > 0 else 0
            segment_end = (
                breakpoints[skill_idx] - 1
                if skill_idx < len(breakpoints)
                else ep_meta.get("length", 0) - 1
            )

            if segment_end <= segment_start:
                continue

            # Add frames from this segment
            frames_to_add = list(
                range(
                    global_start_of_ep + segment_start,
                    global_start_of_ep + segment_end + 1,
                )
            )
            self.sampled_indices.extend(frames_to_add)
            total_segments_found += 1

        logging.info(
            f"SkillSegmentSampler: Found {total_segments_found} segments with skill '{target_skill_id}'"
        )
        if total_segments_skipped_due_to_status > 0:
            logging.info(
                f"SkillSegmentSampler: Skipped {total_segments_skipped_due_to_status} segments due to unacceptable status"
            )
        logging.info(
            f"SkillSegmentSampler: Total frames sampled: {len(self.sampled_indices)}"
        )

    def __iter__(self):
        indices = self.sampled_indices[:]  # Use a copy
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.epoch)
            perm = torch.randperm(len(indices), generator=generator).tolist()
            indices = [indices[i] for i in perm]
            self.epoch += 1
        return iter(indices)

    def __len__(self):
        return len(self.sampled_indices)


class SkillTransitionSampler(torch.utils.data.Sampler):
    def __init__(
        self,
        dataset: LeRobotSingleDataset,
        skill_sequence_key: str = "",
        breakpoint_key: str = "frame_labels.breakpoints",
        status_key: str = "quality",
        acceptable_statuses: List[str] = ["smooth"],
        shuffle: bool = True,
    ):
        """
        Samples frames at skill transition points (breakpoints) from episodes.
        For each episode, it takes the first frame of each skill segment and the last frame
        of each skill segment.

        Args:
            dataset: LeRobotSingleDataset instance
            skill_sequence_key: Key in episode metadata for skill sequence list
            breakpoint_key: Key in episode metadata for breakpoint lists
            status_key: Key in episode metadata for status lists
            acceptable_statuses: List of status strings considered usable
            shuffle: Whether to shuffle the final list of frame indices
        """
        #print("DEBUG: SkillTransitionSampler.__init__ called!")
        super().__init__(dataset)
        self.dataset = dataset
        self.shuffle = shuffle
        self.epoch = 0
        self.sampled_indices: List[int] = []
        total_episodes_found = 0
        total_episodes_skipped_due_to_status = 0

        loaded_episodes_original_indices = dataset.episodes
        episode_data_index_map = dataset.episode_data_index

        for local_list_idx, original_ep_idx in enumerate(
            loaded_episodes_original_indices
        ):
            #print(f"DBG: SkillTransitionSampler processing episode {original_ep_idx} (local index {local_list_idx})")
            ep_meta = next(
                (
                    meta
                    for meta in dataset.meta.episodes
                    if meta["episode_index"] == original_ep_idx
                ),
                None,
            )

            if ep_meta is None:
                logging.warning(
                    f"SkillTransitionSampler: Metadata for ep_idx {original_ep_idx} not found. Skipping."
                )
                continue

            # Get skill sequence
            skill_sequence = ep_meta["frame_labels"]["skill"]["skill_sequence"]
            # if not isinstance(skill_sequence, list) or len(skill_sequence) < 2:
            #     continue  # Skip if skill sequence invalid or too short

            # Get corresponding breakpoints
            breakpoints = ep_meta["frame_labels"]["skill"]["breakpoints"]

            if (
                not isinstance(breakpoints, list)
                or len(breakpoints) != len(skill_sequence) - 1
            ):
                logging.warning(
                    f"SkillTransitionSampler: Ep_idx {original_ep_idx} has mismatched breakpoints. Skipping."
                )
                continue

            # Check for duplicate breakpoints
            if len(set(breakpoints)) != len(breakpoints):
                logging.warning(
                    f"SkillTransitionSampler: Ep_idx {original_ep_idx} has duplicate breakpoints {breakpoints}. Skipping."
                )
                continue

            # Get status for this episode
            statuses = ep_meta.get(status_key, [])
            if isinstance(statuses, list):
                if not all(status in acceptable_statuses for status in statuses):
                    total_episodes_skipped_due_to_status += 1
                    continue

            # Calculate global start of episode
            global_start_of_ep = episode_data_index_map["from"][local_list_idx].item()
            episode_length = ep_meta.get("length", 0)

            # Create a set to track unique indices for this episode
            episode_indices = set()

            # Add first frame of first skill
            #print(f"DBG: SkillTransitionSampler processing episode {original_ep_idx}")
            #breakpoint()
            episode_indices.add(global_start_of_ep)

            # Add frames at each breakpoint
            for breakpoint in breakpoints:
                if 0 <= breakpoint < episode_length:
                    episode_indices.add(global_start_of_ep + breakpoint//4-1)
                    episode_indices.add(global_start_of_ep + breakpoint//2 -1)
                    episode_indices.add(global_start_of_ep + 3*breakpoint//4 -1)
                    # Last frame of previous skill ## TODO: hack for breakpoint 0, should only be one 0
                    episode_indices.add(
                        max(global_start_of_ep + breakpoint - 1, global_start_of_ep)
                    )
                    # First frame of next skill
                    episode_indices.add(global_start_of_ep + breakpoint)

            # Add last frame of last skill
            episode_indices.add(global_start_of_ep + episode_length - 1)

            # Add the sorted unique indices to the sampled indices
            self.sampled_indices.extend(sorted(episode_indices))

            total_episodes_found += 1

        logging.info(
            f"SkillTransitionSampler: Found {total_episodes_found} valid episodes"
        )
        if total_episodes_skipped_due_to_status > 0:
            logging.info(
                f"SkillTransitionSampler: Skipped {total_episodes_skipped_due_to_status} episodes due to unacceptable status"
            )
        logging.info(
            f"SkillTransitionSampler: Total frames sampled: {len(self.sampled_indices)}"
        )

    def __iter__(self):
        indices = self.sampled_indices[:]  # Use a copy
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.epoch)
            perm = torch.randperm(len(indices), generator=generator).tolist()
            indices = [indices[i] for i in perm]
            self.epoch += 1
        return iter(indices)

    def __len__(self):
        return len(self.sampled_indices)
