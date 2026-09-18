'''
Author: JihaiZhao jihai518@gmail.com
Date: 2025-06-07 23:08:37
LastEditors: JihaiZhao jihai518@gmail.com
LastEditTime: 2025-06-09 18:57:34
FilePath: /code/projects/robot_learning/robot_learning/utils/TSDF.py
Description: TSDF volume integration for multiple depth images.
adapted from https://github.com/HaojHuang/Edge-Grasp-Network/blob/4a38e4a08a00fc61bc4d51098eb0e01c4a28cd47/simulator/perception.py
'''
import open3d as o3d
import numpy as np


class TSDFVolume(object):
    """Integration of multiple depth images using a TSDF."""

    def __init__(self, size, resolution):
        self.size = size
        self.resolution = resolution
        self.voxel_size = self.size / self.resolution
        self.sdf_trunc = 4 * self.voxel_size

        self._volume = o3d.pipelines.integration.UniformTSDFVolume(
            length=self.size,
            resolution=self.resolution,
            sdf_trunc=self.sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor,
        )

    def integrate(self, depth_img, intrinsic, extrinsic):
        """
        Args:
            depth_img: The depth image.
            intrinsic: The intrinsic parameters of a pinhole camera model.
            extrinsics: The transform from the TSDF to camera coordinates, T_eye_task.
        """
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.empty_like(depth_img)),
            o3d.geometry.Image(depth_img),
            depth_scale=1.0,
            depth_trunc=2.0,
            convert_rgb_to_intensity=False,
        )

        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            width=intrinsic.width,
            height=intrinsic.height,
            fx=intrinsic.fx,
            fy=intrinsic.fy,
            cx=intrinsic.cx,
            cy=intrinsic.cy,
        )

        # The extrinsic should be a 4x4 matrix
        self._volume.integrate(rgbd, intrinsic, extrinsic)

    def get_grid(self):
        """
        Get the TSDF grid.
        Returns:
            tsdf_grid: The TSDF grid.
        """
        # TODO(mbreyer) very slow (~35 ms / 50 ms of the whole pipeline)
        shape = (1, self.resolution, self.resolution, self.resolution)
        tsdf_grid = np.zeros(shape, dtype=np.float32)
        voxels = self._volume.extract_voxel_grid().get_voxels()
        for voxel in voxels:
            i, j, k = voxel.grid_index
            tsdf_grid[0, i, j, k] = voxel.color[0]
        return tsdf_grid

    def get_cloud(self):
        """
        Get the point cloud.
        Returns:
            point_cloud: The point cloud.
        """
        return self._volume.extract_point_cloud()

    def get_mesh(self):
        """
        Get the triangle mesh.
        Returns:
            triangle_mesh: The triangle mesh.
        """
        return self._volume.extract_triangle_mesh()


def create_tsdf(size, resolution, depth_imgs, intrinsic, extrinsics):
    """
    Create the TSDF volume.
    Args:
        size: The size of the TSDF volume.
        resolution: The resolution of the TSDF volume.
        depth_imgs: The depth images.
        intrinsic: The intrinsic parameters of a pinhole camera model.
        extrinsics: The transform from the TSDF to camera coordinates, T_eye_task.
    Returns:
        tsdf: The TSDF volume.
    """
    tsdf = TSDFVolume(size, resolution)
    for i in range(depth_imgs.shape[0]):
        extrinsic = extrinsics[i]
        tsdf.integrate(depth_imgs[i], intrinsic, extrinsic)
    return tsdf
