import robot_common.dataset.dataset_utils.video_utils as video_utils

video_utils.decode_all_video_frames_torchvision(
video_path="/scratch/szx/data/pour_1000/videos/chunk-000/observation_images_head/episode_000142.mp4",
    backend="pyav",
)

