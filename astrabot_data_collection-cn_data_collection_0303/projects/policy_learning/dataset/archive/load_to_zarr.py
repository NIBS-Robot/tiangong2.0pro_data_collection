"""
Author: Si-Yuan Huang
Date: 2024-11-26 15:58:48
LastEditors: Si-Yuan Huang siyuan.huang@quantgroup.com
LastEditTime: 2025-02-11 17:49:38
FilePath: /code/policy_learning_pipline/robot_learning/dataset/common/load_to_zarr.py
Description:
        load_from_*: Loaders for loading raw demonstrations to zarr root,
    which is used to initialize the replay buffer (ZarrWrapper).
"""

from tqdm import tqdm
from filelock import FileLock

# from threadpoolctl import threadpool_limits
import concurrent.futures
import multiprocessing
import numpy as np
import zarr
import os
import av
import pathlib
import h5py

# from numcodecs import Jpeg2k
from typing import Union, Dict, Optional
from robot_common.utils.cv2_util import get_image_transform
from robot_common.dataset.dataset_utils.zarr_util import (
    resolve_array_chunks,
    resolve_array_compressor,
)
import numcodecs
from robot_common.dataset.dataset_utils.imagecodecs_numcodecs import register_codecs, Jpeg2k
from robot_common.utils.video_recorder import read_video

# from matplotlib import pyplot as plt
# from dp_learning.dataset.utils.shape_meta_parser import (
#     action_shape_parser,
#     obs_key_shape_parser
# )
# from dp_learning.dataset.utils.reach_tape_parser import load_tape_data_to_wrapper


def load_from_video_zarr(
    dataset_path,
    shape_meta,
    out_store=None,
    lowdim_compressor: Optional[numcodecs.abc.Codec] = None,
    image_compressor: Optional[numcodecs.abc.Codec] = None,
    n_decoding_threads: int = None,
    n_encoding_threads: int = None,
    max_inflight_tasks: int = None,
    use_cache: bool = False,
    verify_read: bool = True,
    debug: bool = True,
):
    """This method follows real robot data format from DP real-pushT dataset."""
    register_codecs()
    # TODO: get rid of unnecessary keys
    rgb_keys = list()
    lowdim_keys = list()
    out_resolutions = dict()  # Image shape in (w, h)
    lowdim_shapes = dict()
    obs_shape_meta = shape_meta["obs"]
    for key, attr in obs_shape_meta.items():
        type = attr.get("type", "low_dim")
        shape = tuple(attr.get("shape"))
        if type == "rgb":
            rgb_keys.append(key)
            c, h, w = shape
            out_resolutions[key] = (w, h)
        elif type == "low_dim":
            lowdim_keys.append(key)
            lowdim_shapes[key] = tuple(shape)
            if "pose" in key:
                assert tuple(shape) in [(2,), (6,)]
    lowdim_keys.append("action")

    if out_store is None:
        out_store = zarr.MemoryStore()

    save_loaded_dataset = False
    if use_cache:
        cache_zarr_path = os.path.join(
            dataset_path, "real_robot.zarr.zip"
        )  # TODO: naming of the file.
        if not os.path.exists(cache_zarr_path):
            print(
                f"Cannot find cached dataset at {cache_zarr_path}. Will be stored after loading..."
            )
            save_loaded_dataset = True
        else:
            # Load from cache
            print("Dataset loaded from cached file.")
            root = load_from_zarr(
                cache_zarr_path, store=out_store, single_chunks=lowdim_keys
            )
            return root

    # Threads # > 16 causes warning
    if n_decoding_threads is None:
        n_decoding_threads = min(multiprocessing.cpu_count(), 16)
    if n_encoding_threads is None:
        n_encoding_threads = min(multiprocessing.cpu_count(), 16)
    if max_inflight_tasks is None:
        max_inflight_tasks = n_encoding_threads * 5
    if image_compressor is None:
        image_compressor = Jpeg2k(level=25)

    input_path = pathlib.Path(os.path.expanduser(dataset_path))
    in_zarr_path = input_path.joinpath("replay_buffer.zarr")
    in_video_dir = input_path.joinpath("videos")
    print("Lowdim keys:", lowdim_keys)
    print("rgb keys:", lowdim_keys)
    root = load_from_zarr(
        in_zarr_path,
        store=out_store,
        single_chunks=lowdim_keys,
        compressors=lowdim_compressor,
    )
    data_group = root["data"]
    meta_group = root["meta"]

    # worker function
    def put_img(image_zarr_arr, zarr_idx, img):
        try:
            image_zarr_arr[zarr_idx] = img
            # make sure we can successfully decode
            if verify_read:
                _ = image_zarr_arr[zarr_idx]
            return True
        except Exception as e:
            print(e)
            return False

    n_cameras = 0
    camera_idxs = set()

    # Assume image keys are named like camera_0, camera_1, ...
    image_keys = rgb_keys
    n_cameras = len(image_keys)
    camera_idxs = set(int(x.split("_")[-1]) for x in image_keys)  # (0, 1, 2)

    n_steps = meta_group["episode_ends"][-1]
    episode_ends = list(meta_group["episode_ends"])
    episode_starts = [0] + episode_ends[:-1]
    print("epsode starts", episode_starts[0])
    episode_lengths = np.diff([0] + episode_ends)
    assert len(episode_ends) == len(episode_lengths) == len(episode_starts)
    timestamps = data_group["timestamp"][:]
    dt = timestamps[1] - timestamps[0]  # Fixed interval sampling. 10Hz
    print(f"Total steps: {n_steps}, n_cameras: {n_cameras}, dt: {dt}")
    print(f"Episode #: {len(episode_lengths)}")
    print("Loading data from video files...")

    with tqdm(
        total=n_steps * n_cameras, desc="Loading image data", mininterval=1.0
    ) as pbar:
        # Multithread loading
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=n_encoding_threads
        ) as executor:
            futures = set()
            for episode_idx, episode_length in enumerate(episode_lengths):
                # Set path to episode video
                episode_video_dir = in_video_dir.joinpath(str(episode_idx))
                episode_start = episode_starts[episode_idx]
                episode_video_paths = sorted(
                    episode_video_dir.glob("*.mp4"), key=lambda x: int(x.stem)
                )
                this_camera_idxs = set(int(x.stem) for x in episode_video_paths)
                # Sanity check
                # TODO: Remove it
                if debug:
                    if image_keys is None:
                        for i in this_camera_idxs - camera_idxs:
                            print(f"Unexpected camera {i} at episode {episode_idx}")
                    for i in camera_idxs - this_camera_idxs:
                        print(f"Missing camera {i} at episode {episode_idx}")
                        if image_keys is not None:
                            raise RuntimeError(
                                f"Missing camera {i} at episode {episode_idx}"
                            )
                for video_path in episode_video_paths:
                    camera_idx = int(video_path.stem)
                    if image_keys is not None:
                        # if image_keys provided, skip not used cameras
                        if camera_idx not in camera_idxs:
                            continue
                    # read resolution
                    with av.open(str(video_path.absolute())) as container:
                        video = container.streams.video[0]
                        vcc = video.codec_context
                        this_res = (vcc.width, vcc.height)
                    in_img_res = this_res
                    arr_name = f"camera_{camera_idx}"
                    # figure out save resolution
                    out_img_res = in_img_res
                    if isinstance(out_resolutions, dict):
                        if arr_name in out_resolutions:
                            out_img_res = tuple(out_resolutions[arr_name])
                    elif out_resolutions is not None:
                        out_img_res = tuple(out_resolutions)
                    # allocate array
                    if arr_name not in data_group.keys():
                        print("Created Image key", arr_name)
                        ow, oh = out_img_res
                        _ = data_group.require_dataset(
                            name=arr_name,
                            shape=(n_steps, oh, ow, 3),
                            chunks=(1, oh, ow, 3),
                            compressor=image_compressor,
                            dtype=np.uint8,
                        )
                    image_tf = get_image_transform(
                        input_res=in_img_res, output_res=out_img_res, bgr_to_rgb=False
                    )
                    for step_idx, frame in enumerate(
                        read_video(
                            video_path=str(video_path),
                            dt=dt,
                            img_transform=image_tf,
                            thread_type="FRAME",
                            thread_count=n_decoding_threads,
                        )
                    ):
                        if len(futures) >= max_inflight_tasks:
                            # @=>REF: limit number of inflight tasks
                            completed, futures = concurrent.futures.wait(
                                futures, return_when=concurrent.futures.FIRST_COMPLETED
                            )
                            for f in completed:
                                if not f.result():
                                    raise RuntimeError("Failed to encode image!")
                            pbar.update(len(completed))
                        global_idx = episode_start + step_idx
                        futures.add(
                            executor.submit(
                                put_img, data_group[arr_name], global_idx, frame
                            )
                        )
                        if step_idx == (episode_length - 1):
                            # all slots for this episode are filled
                            break
            completed, futures = concurrent.futures.wait(futures)
            for f in completed:
                if not f.result():
                    raise RuntimeError("Failed to encode image!")
            pbar.update(len(completed))
    if save_loaded_dataset:
        with FileLock(cache_zarr_path + ".lock"):
            with zarr.ZipStore(cache_zarr_path, mode="w") as zip_store:
                zarr.copy_store(root.store, zip_store, if_exists="raise")
        print("Saved to cache")
    return root


def load_from_zarr(
    zarr_path,
    store=zarr.MemoryStore(),
    keys=None,
    single_chunks: list = None,
    chunks: Dict[str, tuple] = dict(),
    compressors: Union[dict, str, numcodecs.abc.Codec] = dict(),
    if_exists="raise",
):
    """Load from zarr w/ rechunking if needed for performance.

    Args:
        zarr_path (_type_): _description_
        store (_type_, optional): _description_. Defaults to zarr.MemoryStore().
        keys (_type_, optional): _description_. Defaults to None.
        single_chunks (list, optional): _description_. Defaults to None.
        chunks (Dict[str,tuple], optional): _description_. Defaults to dict().
        compressors (Union[dict, str, numcodecs.abc.Codec], optional): _description_. Defaults to dict().
        if_exists (str, optional): _description_. Defaults to 'replace'.

    Returns:
        _type_: _description_
    """
    if store is None:
        store = zarr.MemoryStore()
    src_store = zarr.open(os.path.expanduser(zarr_path), "r").store
    src_root = zarr.group(src_store)
    root = zarr.group(store=store)

    # copy without recompression
    n_copied, n_skipped, n_bytes_copied = zarr.copy_store(
        source=src_store,
        dest=store,
        source_path="/meta",
        dest_path="/meta",
        if_exists=if_exists,
    )

    data_group = root.create_group("data", overwrite=True)
    # Load data with recompressing and rechunking.
    if keys is None:
        keys = src_root["data"].keys()
    for key in keys:
        value = src_root["data"][key]
        if single_chunks is not None and key in single_chunks:
            cks = value.shape
            cpr = None
        else:
            cks = resolve_array_chunks(chunks=chunks, key=key, array=value)
            cpr = resolve_array_compressor(
                compressors=compressors, key=key, array=value
            )

        if cks == value.chunks and cpr == value.compressor:
            # copy without recompression
            this_path = "/data/" + key
            n_copied, n_skipped, n_bytes_copied = zarr.copy_store(
                source=src_store,
                dest=store,
                source_path=this_path,
                dest_path=this_path,
                if_exists=if_exists,
            )
        else:
            # copy with recompression
            n_copied, n_skipped, n_bytes_copied = zarr.copy(
                source=value,
                dest=data_group,
                name=key,
                chunks=cks,
                compressor=cpr,
                if_exists=if_exists,
            )
    return root


def load_from_hdf5(
    shape_meta,
    dataset_path,
    abs_action,
    rotation_transformer,
    store=zarr.MemoryStore(),
    n_workers=None,
    max_inflight_tasks=None,
):
    """Load raw demonstrations from hdf5 file to zarr root.
       Currently assuming the raw demonstrations are stored in a hdf5 file with the robomimic structure.
       TODO: Modify after we have a decided structure for raw demonstrations.

    Args:
        shape_meta (_type_): _description_
        dataset_path (_type_): _description_
        abs_action (_type_): _description_
        rotation_transformer (_type_): _description_
        store (_type_, optional): _description_. Defaults to zarr.MemoryStore().
        n_workers (_type_, optional): _description_. Defaults to None.
        max_inflight_tasks (_type_, optional): _description_. Defaults to None.

    Raises:
        RuntimeError: _description_
        RuntimeError: _description_

    Returns:
        _type_: _description_
    """
    # import h5py
    if n_workers is None:
        n_workers = multiprocessing.cpu_count()
    if max_inflight_tasks is None:
        max_inflight_tasks = n_workers * 5

    # parse shape_meta
    rgb_keys = list()  # ['agentview_image', 'robot0_eye_in_hand_image']
    lowdim_keys = list()  # ['robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos']

    obs_shape_meta = shape_meta["obs"]
    for key, attr in obs_shape_meta.items():
        shape = attr["shape"]
        type = attr.get("type", "low_dim")
        if type == "rgb":
            rgb_keys.append(key)
        elif type == "low_dim":
            lowdim_keys.append(key)

    # construct compressors and chunks
    root = zarr.group(store)
    data_group = root.require_group("data", overwrite=True)
    meta_group = root.require_group("meta", overwrite=True)

    with h5py.File(dataset_path) as file:
        # count total steps
        demos = file["data"]
        # print(demos.keys())
        episode_ends = list()
        prev_end = 0
        ## @=>NOTE Aggregate episode lengths into one array
        ## Number of episodes = len(demos)
        for i in range(len(demos)):
            demo = demos[f"demo_{i}"]
            episode_length = demo["actions"].shape[0]
            episode_end = prev_end + episode_length
            prev_end = episode_end
            episode_ends.append(episode_end)
            print(demo["actions"].shape)
            print(demo["obs"].keys())

        n_steps = episode_ends[-1]  # total number of steps
        episode_starts = [0] + episode_ends[:-1]
        _ = meta_group.array(
            "episode_ends",
            episode_ends,
            dtype=np.int64,
            compressor=None,
            overwrite=True,
        )

        # save lowdim data
        for key in tqdm(lowdim_keys + ["action"], desc="Loading lowdim data"):
            data_key = "obs/" + key
            if key == "action":
                data_key = "actions"
            this_data = list()
            for i in range(len(demos)):
                demo = demos[f"demo_{i}"]
                this_data.append(demo[data_key][:].astype(np.float32))
            this_data = np.concatenate(this_data, axis=0)
            if key == "action":
                ## @=>NOTE: convert actions to specified representation (Rotation6D)
                ## the original actions are in axis-angle representation action shape: (n_steps, 7)
                this_data = _convert_actions(
                    raw_actions=this_data,
                    abs_action=abs_action,
                    rotation_transformer=rotation_transformer,
                )
                assert this_data.shape == (n_steps,) + tuple(
                    shape_meta["action"]["shape"]
                )
            else:
                assert this_data.shape == (n_steps,) + tuple(
                    shape_meta["obs"][key]["shape"]
                )
            _ = data_group.array(
                name=key,
                data=this_data,
                shape=this_data.shape,
                chunks=this_data.shape,
                compressor=None,
                dtype=this_data.dtype,
            )

        def img_copy(zarr_arr, zarr_idx, hdf5_arr, hdf5_idx):
            try:
                zarr_arr[zarr_idx] = hdf5_arr[hdf5_idx]
                # make sure we can successfully decode
                _ = zarr_arr[zarr_idx]  # immediately read back to ensure correctness
                return True
            except Exception as e:
                print(e)
                return False

        with tqdm(
            total=n_steps * len(rgb_keys), desc="Loading image data", mininterval=1.0
        ) as pbar:
            # one chunk per thread, therefore no synchronization needed
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=n_workers
            ) as executor:
                futures = set()
                for key in rgb_keys:
                    data_key = "obs/" + key
                    shape = tuple(shape_meta["obs"][key]["shape"])
                    c, h, w = shape
                    ##@=>NOTE use jpeg2k compression
                    this_compressor = Jpeg2k(level=20)
                    img_arr = data_group.require_dataset(
                        name=key,
                        shape=(n_steps, h, w, c),
                        chunks=(1, h, w, c),  # one image per chunk
                        compressor=this_compressor,
                        dtype=np.uint8,
                    )  # not normalized.
                    for episode_idx in range(len(demos)):
                        demo = demos[f"demo_{episode_idx}"]
                        hdf5_arr = demo["obs"][key]
                        for hdf5_idx in range(hdf5_arr.shape[0]):
                            if len(futures) >= max_inflight_tasks:
                                # limit number of inflight tasks
                                completed, futures = concurrent.futures.wait(
                                    futures,
                                    return_when=concurrent.futures.FIRST_COMPLETED,
                                )
                                for f in completed:
                                    if not f.result():
                                        raise RuntimeError("Failed to encode image!")
                                pbar.update(len(completed))

                            zarr_idx = (
                                episode_starts[episode_idx] + hdf5_idx
                            )  # aggregate episode lengths
                            # add to zarr
                            futures.add(
                                executor.submit(
                                    img_copy, img_arr, zarr_idx, hdf5_arr, hdf5_idx
                                )
                            )
                completed, futures = concurrent.futures.wait(futures)
                for f in completed:
                    if not f.result():
                        raise RuntimeError("Failed to encode image!")
                pbar.update(len(completed))
    return root


def _convert_actions(raw_actions, abs_action, rotation_transformer):
    """TODO: Tailor this function to specific needs.
    For robomimic:
    Currently, it assumes the actions are 7-dimensional [position - axis-angle - gripper] representations.
    Will be converted to 10-dimensional [position - rotation_6d - gripper] representations.

    Args:
        raw_actions (_type_): _description_
        abs_action (_type_): _description_
        rotation_transformer (_type_): _description_

    Returns:
        _type_: _description_
    """
    actions = raw_actions
    if abs_action:
        is_dual_arm = False
        if raw_actions.shape[-1] == 14:
            # dual arm
            raw_actions = raw_actions.reshape(-1, 2, 7)
            is_dual_arm = True

        pos = raw_actions[..., :3]
        rot = raw_actions[..., 3:6]  #
        gripper = raw_actions[..., 6:]
        rot = rotation_transformer.forward(rot)
        raw_actions = np.concatenate([pos, rot, gripper], axis=-1).astype(np.float32)

        if is_dual_arm:
            raw_actions = raw_actions.reshape(-1, 20)
        actions = raw_actions
    return actions


MAP_DATASET_TYPE_TO_LOADER = {
    "real_pusht": load_from_video_zarr,
    "zarr": load_from_zarr,
    "hdf5": load_from_hdf5,
    # 'reach_tape': load_tape_data_to_wrapper
}


def test():
    # zarr_path = "data/dummy_data.zarr"
    # chunks = {"action":(100, 3), "obs": (100,3)}
    # root = load_from_zarr(zarr_path, single_chunk=True)
    # print(root.tree())
    # print("action_chunk", root['data']["action"].chunks)
    # print("obs_chunk", root['data']["obs"].chunks)
    # group_keys = root.group_keys()
    # print(next(iter(group_keys))[1])

    # episode_lengths = np.diff([0] + [1, 3])
    # print(episode_lengths)
    image_shape = [3, 240, 320]  # [channels, height, width]

    # Path to the dataset
    dataset_path = "data/pusht_real/real_pusht_20230105"

    # Define the shape metadata for observations and actions
    shape_meta = {
        # Observation space configuration
        "obs": {
            "camera_1": {"shape": image_shape, "type": "rgb"},
            "camera_3": {"shape": image_shape, "type": "rgb"},
            "robot_eef_pose": {"shape": [2], "type": "low_dim"},  # 2D position
        },
        "action": {"shape": [2]},  # 2D action space
    }
    dataset_path = "data/pusht_real/real_pusht_20230105"
    root = load_from_video_zarr(
        dataset_path, shape_meta, use_cache=True, verify_read=True
    )
    print(root["data"]["camera_1"].chunks)
    import matplotlib.pyplot as plt

    plt.imshow(root["data"]["camera_1"][10])
    plt.show()


if __name__ == "__main__":
    test()
