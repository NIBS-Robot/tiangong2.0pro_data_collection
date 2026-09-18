'''
Author: Adapted from umi_image_dataset.py
Date: 2025-02-07 15:11:19
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-03-18 09:56:25
FilePath: /code/policy_learning_pipline/robot_learning/dataset/umi_dataset.py
Description: Dataset class for loading UMI data from zarr format and converting it to a format
            compatible with the training pipeline. Supports sequence sampling, data normalization,
            and image transformations.
'''

from datetime import datetime
from typing import Dict, Optional
import torch
import numpy as np
import zarr
import os
import shutil
from filelock import FileLock
import pathlib
import copy
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from robot_common.datasets.base_dataset import BaseDataset
from policy_learning.common.normalizer import LinearNormalizer
from robot_learning.dataset.umi_utils.replay_buffer import ReplayBuffer
from robot_learning.dataset.umi_utils.sampler import SequenceSampler, get_val_mask
from robot_learning.dataset.umi_utils.normalize_util import (
    get_range_normalizer_from_stat,
    get_image_identity_normalizer,
    get_identity_normalizer_from_stat,
    array_to_stats,
    concatenate_normalizer
)
from robot_common.utils.pytorch_util import dict_apply
from robot_learning.dataset.umi_utils.pose_util import pose_to_mat, mat_to_pose10d
from robot_learning.dataset.umi_utils.pose_repr_util import convert_pose_mat_rep
from robot_common.dataset.dataset_utils.imagecodecs_numcodecs import register_codecs
register_codecs()


class UmiImageDataset(BaseDataset):

    def __init__(
        self,
        shape_meta: dict,
        dataset_path: str,
        cache_dir: Optional[str] = None,
        pose_repr: dict = {},
        action_padding: bool = False,
        temporally_independent_normalization: bool = False,
        repeat_frame_prob: float = 0.0,
        seed: int = 42,
        val_ratio: float = 0.0,
        max_duration: Optional[float] = None
    ):
        self.pose_repr = pose_repr
        self.obs_pose_repr = self.pose_repr.get('obs_pose_repr', 'rel')
        self.action_pose_repr = self.pose_repr.get('action_pose_repr', 'rel')
        
        if cache_dir is None:
            # load into memory store
            with zarr.ZipStore(dataset_path, mode='r') as zip_store:
                replay_buffer = ReplayBuffer.copy_from_store(
                    src_store=zip_store, 
                    store=zarr.MemoryStore()
                )
                print("Available keys in zarr dataset:", list(replay_buffer.keys()))
        else:
            # determine path name
            mod_time = os.path.getmtime(dataset_path)
            stamp = datetime.fromtimestamp(mod_time).isoformat()
            stem_name = os.path.basename(dataset_path).split('.')[0]
            cache_name = '_'.join([stem_name, stamp])
            cache_dir = pathlib.Path(os.path.expanduser(cache_dir))
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_dir.joinpath(cache_name + '.zarr.mdb')
            lock_path = cache_dir.joinpath(cache_name + '.lock')
            
            # load cached file
            print('Acquiring lock on cache.')
            with FileLock(lock_path):
                # cache does not exist
                if not cache_path.exists():
                    try:
                        with zarr.LMDBStore(
                            str(cache_path),     
                            writemap=True,
                            metasync=False,
                            sync=False,
                            map_async=True,
                            lock=False
                        ) as lmdb_store:
                            with zarr.ZipStore(dataset_path, mode='r') as zip_store:
                                print(f"Copying data to {str(cache_path)}")
                                ReplayBuffer.copy_from_store(
                                    src_store=zip_store,
                                    store=lmdb_store
                                )
                        print("Cache written to disk!")
                    except Exception as e:
                        shutil.rmtree(cache_path)
                        raise e
            
            # open read-only lmdb store
            store = zarr.LMDBStore(str(cache_path), readonly=True, lock=False)
            replay_buffer = ReplayBuffer.create_from_group(
                group=zarr.group(store)
            )
        
        self.num_robot = 1
        rgb_keys = list()
        lowdim_keys = list()
        key_horizon = dict()
        key_down_sample_steps = dict()
        key_latency_steps = dict()
        # Get all observation keys (those that start with 'observation_')
        obs_keys = [k for k in shape_meta.keys() if k.startswith('observation_')]
        
        # Create key mapping between config keys and dataset keys
        self.key_mapping = {
            'observation_images_gopro': 'camera0_rgb',
            'observation_states_ee_pose': ['robot0_eef_pos', 'robot0_eef_rot_axis_angle'],
            'observation_states_gripper_position': 'robot0_gripper_width'
        }
        
        # Create reverse mapping for dataset keys to config keys
        self.reverse_mapping = {}
        for config_key, dataset_key in self.key_mapping.items():
            if isinstance(dataset_key, list):
                for k in dataset_key:
                    self.reverse_mapping[k] = config_key
            else:
                self.reverse_mapping[dataset_key] = config_key

        for key in obs_keys:
            # solve obs type
            dtype = shape_meta[key].get('dtype', 'float32')
            if dtype == 'video':
                rgb_keys.append(key)
            elif dtype == 'float32':
                lowdim_keys.append(key)

            # Add default values for missing fields
            # TODO(Zhexin): Bug here
            key_horizon[key] = shape_meta[key].get('horizon', 16)  # Changed to match target size
            key_latency_steps[key] = shape_meta[key].get('latency_steps', 0)
            key_down_sample_steps[key] = shape_meta[key].get('down_sample_steps', 1)

            # Map the config key to dataset key(s) for horizon, latency, and down_sample
            dataset_key = self.key_mapping[key]
            if isinstance(dataset_key, list):
                for k in dataset_key:
                    key_horizon[k] = key_horizon[key]
                    key_latency_steps[k] = key_latency_steps[key]
                    key_down_sample_steps[k] = key_down_sample_steps[key]
            else:
                key_horizon[dataset_key] = key_horizon[key]
                key_latency_steps[dataset_key] = key_latency_steps[key]
                key_down_sample_steps[dataset_key] = key_down_sample_steps[key]

        # solve action
        key_horizon['action'] = 16  # Changed to match observation horizon
        key_latency_steps['action'] = 0
        key_down_sample_steps['action'] = 1

        val_mask = get_val_mask(
            n_episodes=replay_buffer.n_episodes, 
            val_ratio=val_ratio,
            seed=seed
        )
        train_mask = ~val_mask

        self.sampler_lowdim_keys = list()
        for key in lowdim_keys:
            if 'wrt' not in key:
                self.sampler_lowdim_keys.append(key)
    
        for key in replay_buffer.keys():
            if key.endswith('_demo_start_pose') or key.endswith('_demo_end_pose'):
                self.sampler_lowdim_keys.append(key)
                # Get the corresponding config key if it exists
                config_key = self.reverse_mapping.get(key, 'observation_states_ee_pose')
                key_horizon[key] = shape_meta[config_key].get('horizon', 2)
                key_latency_steps[key] = shape_meta[config_key].get('latency_steps', 0)
                key_down_sample_steps[key] = shape_meta[config_key].get('down_sample_steps', 1)

        # Map the sampler keys to actual dataset keys
        sampler_rgb_keys = [self.key_mapping[k] for k in rgb_keys]
        sampler_lowdim_keys = []
        for k in lowdim_keys:
            if isinstance(self.key_mapping[k], list):
                sampler_lowdim_keys.extend(self.key_mapping[k])
            else:
                sampler_lowdim_keys.append(self.key_mapping[k])

        sampler = SequenceSampler(
            shape_meta=shape_meta,
            replay_buffer=replay_buffer,
            rgb_keys=sampler_rgb_keys,
            lowdim_keys=sampler_lowdim_keys,
            key_horizon=key_horizon,
            key_latency_steps=key_latency_steps,
            key_down_sample_steps=key_down_sample_steps,
            episode_mask=train_mask,
            action_padding=action_padding,
            repeat_frame_prob=repeat_frame_prob,
            max_duration=max_duration
        )
        self.shape_meta = shape_meta
        self.replay_buffer = replay_buffer
        self.rgb_keys = rgb_keys
        self.lowdim_keys = lowdim_keys
        self.key_horizon = key_horizon
        self.key_latency_steps = key_latency_steps
        self.key_down_sample_steps = key_down_sample_steps
        self.val_mask = val_mask
        self.action_padding = action_padding
        self.repeat_frame_prob = repeat_frame_prob
        self.max_duration = max_duration
        self.sampler = sampler
        self.temporally_independent_normalization = temporally_independent_normalization
        self.threadpool_limits_is_applied = False

    
    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            shape_meta=self.shape_meta,
            replay_buffer=self.replay_buffer,
            rgb_keys=self.rgb_keys,
            lowdim_keys=self.sampler_lowdim_keys,
            key_horizon=self.key_horizon,
            key_latency_steps=self.key_latency_steps,
            key_down_sample_steps=self.key_down_sample_steps,
            episode_mask=self.val_mask,
            action_padding=self.action_padding,
            repeat_frame_prob=self.repeat_frame_prob,
            max_duration=self.max_duration
        )
        val_set.val_mask = ~self.val_mask
        return val_set
    
    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        normalizer = LinearNormalizer()

        # enumerate the dataset and save low_dim data
        data_cache = {key: list() for key in self.lowdim_keys + ['action']}
        self.sampler.ignore_rgb(True)
        dataloader = torch.utils.data.DataLoader(
            dataset=self,
            batch_size=64,
            num_workers=32,
        )
        for batch in tqdm(dataloader, desc='iterating dataset to get normalization'):
            for key in self.lowdim_keys:
                data_cache[key].append(copy.deepcopy(batch[key]))  # Direct access without 'obs'
            data_cache['action'].append(copy.deepcopy(batch['action']))
        self.sampler.ignore_rgb(False)

        for key in data_cache.keys():
            data_cache[key] = np.concatenate(data_cache[key])
            assert data_cache[key].shape[0] == len(self.sampler)
            assert len(data_cache[key].shape) == 3
            B, T, D = data_cache[key].shape
            if not self.temporally_independent_normalization:
                data_cache[key] = data_cache[key].reshape(B * T, D)

        # action
        assert data_cache['action'].shape[-1] % self.num_robot == 0
        dim_a = data_cache['action'].shape[-1] // self.num_robot
        action_normalizers = list()
        for i in range(self.num_robot):
            action_normalizers.append(get_range_normalizer_from_stat(array_to_stats(data_cache['action'][..., i * dim_a: i * dim_a + 3])))  # pos
            action_normalizers.append(get_identity_normalizer_from_stat(array_to_stats(data_cache['action'][..., i * dim_a + 3: (i + 1) * dim_a - 1])))  # rot
            action_normalizers.append(get_range_normalizer_from_stat(array_to_stats(data_cache['action'][..., (i + 1) * dim_a - 1: (i + 1) * dim_a])))  # gripper

        normalizer['action'] = concatenate_normalizer(action_normalizers)

        # obs
        for key in self.lowdim_keys:
            stat = array_to_stats(data_cache[key])

            if key.endswith('_ee_pose'):  # Handle the combined ee pose
                # First 3 dimensions are position, rest are rotation
                pos_normalizer = get_range_normalizer_from_stat(array_to_stats(data_cache[key][..., :3]))
                rot_normalizer = get_identity_normalizer_from_stat(array_to_stats(data_cache[key][..., 3:]))
                this_normalizer = concatenate_normalizer([pos_normalizer, rot_normalizer])
            elif key.endswith('_gripper_position'):  # Handle gripper position
                this_normalizer = get_range_normalizer_from_stat(stat)
            elif key.endswith('pos') or 'pos_wrt' in key:
                this_normalizer = get_range_normalizer_from_stat(stat)
            elif key.endswith('pos_abs'):
                this_normalizer = get_range_normalizer_from_stat(stat)
            elif key.endswith('rot_axis_angle') or 'rot_axis_angle_wrt' in key:
                this_normalizer = get_identity_normalizer_from_stat(stat)
            elif key.endswith('gripper_width'):
                this_normalizer = get_range_normalizer_from_stat(stat)
            else:
                print(f"Unsupported key for normalization: {key}")
                raise RuntimeError(f'unsupported key: {key}')
            normalizer[key] = this_normalizer

        # image
        for key in self.rgb_keys:
            normalizer[key] = get_image_identity_normalizer()
        return normalizer

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if not self.threadpool_limits_is_applied:
            threadpool_limits(1)
            self.threadpool_limits_is_applied = True
        data = self.sampler.sample_sequence(idx)

        obs_dict = dict()
        # Handle RGB keys with mapping
        for key in self.rgb_keys:
            dataset_key = self.key_mapping[key]
            if dataset_key not in data:
                continue
            # move channel last to channel first  # T,H,W,C
            # convert uint8 image to float32
            obs_dict[key] = np.moveaxis(data[dataset_key], -1, 1).astype(np.float32) / 255.
            # T,C,H,W
            del data[dataset_key]

        # Handle lowdim keys with mapping
        for key in self.lowdim_keys:
            dataset_key = self.key_mapping[key]
            if isinstance(dataset_key, list):
                # Handle combined keys (like ee_pose)
                obs_dict[key] = np.concatenate([
                    data[k].astype(np.float32) for k in dataset_key
                ], axis=-1)
                for k in dataset_key:
                    del data[k]
            else:
                obs_dict[key] = data[dataset_key].astype(np.float32)
                del data[dataset_key]
        
        # generate relative pose between two ees
        # HACK: temporarily disable multi-robot support
        self.num_robot = 1
        pose_mat = pose_to_mat(obs_dict['observation_states_ee_pose'])

        # generate relative pose with respect to episode start
        if 'observation_states_ee_pose_wrt_start' in self.shape_meta:
            # get start pose
            start_pose = obs_dict['demo_start_pose'][0]
            # HACK: add noise to episode start pose
            start_pose += np.random.normal(
                scale=[0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
                size=start_pose.shape
            )
            start_pose_mat = pose_to_mat(start_pose)
            rel_obs_pose_mat = convert_pose_mat_rep(
                pose_mat,
                base_pose_mat=start_pose_mat,
                pose_rep='relative',
                backward=False
            )
            
            rel_obs_pose = mat_to_pose10d(rel_obs_pose_mat)
            obs_dict['observation_states_ee_pose_wrt_start'] = rel_obs_pose[:, 3:]

        del_keys = list()
        for key in obs_dict:
            if key.endswith('_demo_start_pose') or key.endswith('_demo_end_pose'):
                del_keys.append(key)
        for key in del_keys:
            del obs_dict[key]

        # convert pose to mat for action
        action_mat = pose_to_mat(data['action'][..., :6])
        
        # solve relative obs
        obs_pose_mat = convert_pose_mat_rep(
            pose_mat, 
            base_pose_mat=pose_mat[-1],
            pose_rep=self.obs_pose_repr,
            backward=False
        )
        action_pose_mat = convert_pose_mat_rep(
            action_mat, 
            base_pose_mat=pose_mat[-1],
            pose_rep=self.obs_pose_repr,
            backward=False
        )
    
        # convert pose to pos + rot6d representation
        obs_pose = mat_to_pose10d(obs_pose_mat)
        action_pose = mat_to_pose10d(action_pose_mat)
    
        action_gripper = data['action'][..., 6:7]
        data['action'] = np.concatenate([action_pose, action_gripper], axis=-1)

        # update observation pose
        obs_dict['observation_states_ee_pose'] = np.concatenate([
            obs_pose[:, :3],   # position
            obs_pose[:, 3:]    # rotation
        ], axis=-1)
        
        # Convert all observations and actions to torch tensors in a flat dictionary
        torch_data = dict_apply(obs_dict, torch.from_numpy)  # Convert all observations to torch tensors
        torch_data['action'] = torch.from_numpy(data['action'].astype(np.float32))  # Add action to the same level
        return torch_data
