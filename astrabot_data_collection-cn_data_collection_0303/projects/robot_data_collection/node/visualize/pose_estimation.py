# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

# import pyrealsense2 as rs
import os
import trimesh
import argparse
import numpy as np
import sys
import requests
import base64
import cv2
import time
import socket
from estimater import *  # noqa: F403
from datareader import *  # noqa: F403
import logging

sys.path.append("/home/qtus/FoundationPose")  # Add the path to system path


def get_host_ip():
    try:
        # Get host machine IP
        hostname = socket.gethostname()
        host_ip = socket.gethostbyname(hostname)
        return host_ip
    except Exception as e:
        print(f"Error in get_host_ip: {str(e)}")
        return "172.17.0.1"  # Default Docker host IP


def get_sensor_data_from_api():
    try:
        # Try different URLs
        host_ip = get_host_ip()
        urls = [
            f"http://{host_ip}:5000/data",
            "http://host.docker.internal:5000/data",
            "http://localhost:5000/data",
            "http://127.0.0.1:5000/data",
        ]

        for url in urls:
            try:
                print(f"Attempting to connect to {url}...")
                response = requests.get(url, timeout=5)
                if response.status_code == 200:
                    print(f"Successfully connected to {url}")
                    data = response.json()
                    print("Successfully received data from server")

                    # Decode color image
                    print("Decoding color image...")
                    img_bytes = base64.b64decode(data["image"]["data"])
                    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
                    color_image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                    print(f"Color image shape: {color_image.shape}")

                    # Decode depth image and convert to meters
                    print("Decoding depth image...")
                    depth_bytes = base64.b64decode(data["depth"]["data"])
                    depth_array = np.frombuffer(
                        depth_bytes, dtype=np.dtype(data["depth"]["dtype"])
                    )
                    depth_image = depth_array.reshape(data["depth"]["shape"])
                    # Convert uint16 depth to float32 meters
                    depth_image = (
                        depth_image.astype(np.float32) / 1000.0
                    )  # Convert millimeters to meters
                    print(
                        f"Depth image shape: {depth_image.shape}, dtype: {depth_image.dtype}"
                    )

                    # Decode mask
                    print("Decoding mask...")
                    mask_bytes = base64.b64decode(data["mask"]["data"])
                    mask_array = np.frombuffer(
                        mask_bytes, dtype=np.dtype(data["mask"]["dtype"])
                    )
                    mask = mask_array.reshape(data["mask"]["shape"])
                    print(f"Mask shape: {mask.shape}")

                    # Get depth intrinsics
                    print("Getting intrinsics...")
                    depth_intrinsics = data["depth_intrinsics"]
                    print(f"Intrinsics: {depth_intrinsics}")

                    return color_image, depth_image, mask, depth_intrinsics
            except requests.exceptions.RequestException as e:
                print(f"Failed to connect to {url}: {str(e)}")
                continue

        print("Failed to connect to any server URL")
        return None, None, None, None
    except Exception as e:
        print(f"Error in get_sensor_data_from_api: {str(e)}")
        print(f"Error type: {type(e)}")
        import traceback

        traceback.print_exc()
        return None, None, None, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    code_dir = "/home/qtus/FoundationPose"
    parser.add_argument(
        "--mesh_file", type=str, default=f"{code_dir}/demo_data/cup//mesh/cup.obj"
    )
    parser.add_argument("--est_refine_iter", type=int, default=5)
    parser.add_argument("--track_refine_iter", type=int, default=2)
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--debug_dir", type=str, default=f"{code_dir}/debug")
    args = parser.parse_args()

    set_logging_format()  # noqa: F405
    set_seed(0)  # noqa: F405

    color_img, depth_img, mask, intrinsics = get_sensor_data_from_api()
    if intrinsics is None:
        print("Failed to get data from local server. Exiting...")
        sys.exit(1)

    # Now we know intrinsics exists
    fx = intrinsics["fx"]
    fy = intrinsics["fy"]
    ppx = intrinsics["ppx"]
    ppy = intrinsics["ppy"]
    height = intrinsics["height"]
    width = intrinsics["width"]

    K = np.array([[fx, 0, ppx], [0, fy, ppy], [0, 0, 1]])

    mesh = trimesh.load(args.mesh_file)

    debug = args.debug
    debug_dir = args.debug_dir
    # os.system(f'rm -rf {debug_dir}/* && mkdir -p {debug_dir}/track_vis {debug_dir}/ob_in_cam')

    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)

    scorer = ScorePredictor()  # noqa: F405
    refiner = PoseRefinePredictor()  # noqa: F405
    glctx = dr.RasterizeCudaContext()  # noqa: F405
    est = FoundationPose(  # noqa: F405
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        debug_dir=debug_dir,
        debug=debug,
        glctx=glctx,
    )

    logging.info("estimator initialization done")
    print("estimator initialization done")

    try:
        frame_count = 0
        while True:
            # Get new frame data
            color_img, depth_img, mask, new_intrinsics = get_sensor_data_from_api()

            if color_img is None:
                print("Failed to get frame data, retrying in 1 second...")
                time.sleep(1)  # Keep this sleep as it's for error recovery
                continue

            # Resize images
            color_img = cv2.resize(
                color_img, (width, height), interpolation=cv2.INTER_NEAREST
            )
            depth_img = cv2.resize(
                depth_img, (width, height), interpolation=cv2.INTER_NEAREST
            )
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            mask = (mask == 1).astype(bool)
            print("aaaa")
            print("aaaa")
            print("aaaa")
            print("aaaa")
            print("aaaa")
            if frame_count == 0:
                if mask is None:
                    logging.error("Could not get mask from local server")
                    continue

                pose = est.register(
                    K=K,
                    rgb=color_img,
                    depth=depth_img,
                    ob_mask=mask,
                    iteration=args.est_refine_iter,
                )
            else:
                pose = est.track_one(
                    rgb=color_img,
                    depth=depth_img,
                    K=K,
                    iteration=args.track_refine_iter,
                )
                print("bbbb")
                print("bbbb")
                print("bbbb")
                print("bbbb")
                print("bbbb")

            os.makedirs(f"{debug_dir}/ob_in_cam", exist_ok=True)
            # np.savetxt(f'{debug_dir}/ob_in_cam/frame_{frame_count:06d}.txt',
            #           pose.reshape(4,4))

            if debug >= 1:
                center_pose = pose @ np.linalg.inv(to_origin)
                vis = draw_posed_3d_box(  # noqa: F405
                    K, img=color_img, ob_in_cam=center_pose, bbox=bbox
                )
                vis = draw_xyz_axis(  # noqa: F405
                    color_img,
                    ob_in_cam=center_pose,
                    scale=0.1,
                    K=K,
                    thickness=3,
                    transparency=0,
                    is_input_rgb=True,
                )
                # cv2.imshow('Tracking', vis[...,::-1])
                # if cv2.waitKey(1) & 0xFF == ord('q'):
                #     break

            if debug >= 2:
                os.makedirs(f"{debug_dir}/track_vis", exist_ok=True)
                imageio.imwrite(  # noqa: F405
                    f"{debug_dir}/track_vis/frame_{frame_count:06d}.png", vis
                )

            frame_count += 1
            print("cccc")
            print("cccc")
            print("cccc")
            print("cccc")
            print("cccc")
    finally:
        # pipeline.stop()
        cv2.destroyAllWindows()
