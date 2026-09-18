"""
Author: junhao.tu junhao.tu@astrabot.com
Date: 2025-08-14 10:00:00
LastEditors: junhao.tu junhao.tu@astrabot.com
LastEditTime: 2025-11-02 20:13:46
FilePath: /rndcode/projects/robot_data_collection/umi/hardware/camera.py
Description:
"""

from dataclasses import dataclass, field
import numpy as np
import draccus


@dataclass
class BaseCamera(draccus.ChoiceRegistry):
    camera_info_640_480: dict = field(
        default_factory=lambda: {
            "camera_matrix": np.eye(3),
            "distortion_coefficients": np.zeros(5),
            "image_width": 640,
            "image_height": 480,
        }
    )
    camera_info_1920_1080: dict = field(
        default_factory=lambda: {
            "camera_matrix": np.eye(3),
            "distortion_coefficients": np.zeros(5),
            "image_width": 1920,
            "image_height": 1080,
        }
    )

    def get_camera_info(self, image_width: int, image_height: int) -> dict:
        if image_width == 640 and image_height == 480:
            return self.camera_info_640_480
        elif image_width == 1920 and image_height == 1080:
            return self.camera_info_1920_1080
        else:
            raise ValueError(
                f"Unsupported camera resolution: {image_width}x{image_height}"
            )


@BaseCamera.register_subclass("left_camera")
@dataclass
class LeftCamera(BaseCamera):
    camera_info_640_480: dict = field(
        default_factory=lambda: {
            "camera_matrix": np.array(
                [
                    [347.3735360097417, 0.0, 311.5117446867187],
                    [0.0, 348.03616123637966, 278.099098294522],
                    [0.0, 0.0, 1.0],
                ]
            ),
            "distortion_coefficients": np.array(
                [
                    -0.33240261774811936,
                    0.14556691097316213,
                    9.718710937411091e-05,
                    1.019091541616045e-06,
                    -0.034918616283556414,
                ]
            ),
            "image_width": 640,
            "image_height": 480,
        }
    )

    camera_info_1920_1080: dict = field(
        default_factory=lambda: {
            "camera_matrix": np.array(
                [
                    [849.0054143844657, 0.0, 938.5648172953563],
                    [0.0, 853.0807007612497, 627.4422215890523],
                    [0.0, 0.0, 1.0],
                ]
            ),
            "distortion_coefficients": np.array(
                [
                    -0.3827522766584515,
                    0.17472831902479552,
                    0.0005119539044765583,
                    0.0013633781369331859,
                    -0.03986994981776065,
                ]
            ),
            "image_width": 1920,
            "image_height": 1080,
        }
    )


@BaseCamera.register_subclass("right_camera")
@dataclass
class RightCamera(BaseCamera):
    camera_info_640_480: dict = field(
        default_factory=lambda: {
            "camera_matrix": np.array(
                [
                    [347.3735360097417, 0.0, 311.5117446867187],
                    [0.0, 348.03616123637966, 278.099098294522],
                    [0.0, 0.0, 1.0],
                ]
            ),
            "distortion_coefficients": np.array(
                [
                    -0.33240261774811936,
                    0.14556691097316213,
                    9.718710937411091e-05,
                    1.019091541616045e-06,
                    -0.034918616283556414,
                ]
            ),
            "image_width": 640,
            "image_height": 480,
        }
    )
    camera_info_1920_1080: dict = field(
        default_factory=lambda: {
            "camera_matrix": np.array(
                [
                    [906.6904943238183, 0.0, 947.7735630499296],
                    [0.0, 905.6171834253684, 573.8003863373834],
                    [0.0, 0.0, 1.0],
                ]
            ),
            "distortion_coefficients": np.array(
                [
                    -0.3287132326803827,
                    0.0976883945391671,
                    0.001567116428087253,
                    0.0016799013190709866,
                    -0.011937596271155378,
                ]
            ),
            "image_width": 1920,
            "image_height": 1080,
        }
    )


if __name__ == "__main__":
    from robot_data_collection.umi.common.cv_utils import calibrate_camera

    calibrate_camera()
