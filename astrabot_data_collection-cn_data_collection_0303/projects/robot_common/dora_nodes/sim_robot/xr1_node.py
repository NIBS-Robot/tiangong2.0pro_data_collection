'''
Author: connor.jiang
Date: 2025-07-28 20:31:18
LastEditors: connor.jiang
LastEditTime: 2025-08-28 20:20:06
'''

import os
import dora
import pyarrow as pa
import time
import numpy as np
import cv2
import signal
import sys
import atexit
from image_codec import DoraImageCodec, RGB8
# 添加共享内存读取功能
# import sys
# sys.path.append('/home/ubuntu/connor_ws/gitlab_ws/main_ws/code/src/robot_policy/astrabot_simulation/image_server') 
from shared_memory_utils import MultiImageReader

# 全局变量用于存储资源
multi_image_reader = None

def cleanup_resources():
    """清理资源的函数，确保在程序退出时被调用"""
    global multi_image_reader
    if multi_image_reader is not None:
        try:
            print("[XR1_node] Cleaning up shared memory reader...")
            # 只关闭引用，不清除共享内存
            if hasattr(multi_image_reader, 'shm') and multi_image_reader.shm is not None:
                multi_image_reader.shm.close()
                multi_image_reader.shm = None
                print("[XR1_node] Shared memory reference closed, but shared memory preserved.")
            else:
                print("[XR1_node] Shared memory reference already closed.")
        except Exception as e:
            print(f"[XR1_node] Error closing shared memory reader: {e}")
    
    # 关闭所有OpenCV窗口
    try:
        cv2.destroyAllWindows()
        print("[XR1_node] All OpenCV windows closed.")
    except Exception as e:
        print(f"[XR1_node] Error closing OpenCV windows: {e}")

def signal_handler(signum, frame):
    """信号处理器，确保优雅退出"""
    print(f"\n[XR1_node] Received signal {signum}, shutting down gracefully...")
    cleanup_resources()
    sys.exit(0)

def main():
    global multi_image_reader
    
    # 注册清理函数，确保在程序退出时被调用
    atexit.register(cleanup_resources)
    
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # 首先初始化Dora节点
    node = dora.Node()
    print("[XR1_node] Dora node started.")

    # 设置环境变量
    os.environ["TELEOP_MODE"] = "1"
    teleop_mode = bool(int(os.getenv("TELEOP_MODE", 1)))
    print("[XR1_node] Teleop mode: ", teleop_mode)
    
    # 初始化共享内存读取器，仿照image_server.py
    print("[XR1_node] Initializing shared memory reader...")
    try:
        multi_image_reader = MultiImageReader()
        print("[XR1_node] Shared memory reader initialized successfully.")
    except Exception as e:
        print(f"[XR1_node] Error initializing shared memory reader: {e}")
        import traceback
        traceback.print_exc()
        return

    try:
        for event in node:
            if event["type"] == "INPUT":
                dora_id = event["id"]
                dora_data = event["value"]

                if dora_id == "state_tick":
                    try:
                        # 从共享内存读取拼接的图像，仿照image_server.py
                        concatenated_image = multi_image_reader.read_concatenated_image()
                        
                        if concatenated_image is None:
                            # 如果没有图像数据，等待一下再试
                            # print("[XR1_node] No image data available from shared memory.")
                            continue
                        
                        # 分割图像为独立的相机图像
                        height, total_width, channels = concatenated_image.shape
                        single_width = total_width // 5  # 假设有3个相机图像
                        
                        # 分割图像：头部相机、左手相机、右手相机
                        images = {}
                        image_names = ['chest_camera', 'left_wrist_camera', 'right_wrist_camera', 'zed_left_camera', 'zed_right_camera']
                        
                        for i in range(5):
                            if i < len(image_names):
                                start_col = i * single_width
                                end_col = start_col + single_width
                                
                                # 分割单个图像
                                single_image = concatenated_image[:, start_col:end_col, :]
                                images[image_names[i]] = single_image
                        
                        # 显示图像（可选）
                        for name, img in images.items():
                            if img is not None:
                                cv2.imshow(name, img)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord('q'):
                            print("User requested to close all camera windows.")
                            break
                            
                        # 发送图像数据到Dora输出
                        for cam_name, img in images.items():
                            if img is not None:
                                # 使用DoraImageCodec编码图像，按照webcam_node.py的方式
                                image, meta = DoraImageCodec.encode_array(
                                    img, encoding=RGB8(), src_color_format="bgr"
                                )
                                node.send_output(cam_name, image, metadata=meta)
                            else:
                                # 发送空图像
                                empty_image = np.zeros((480, 640, 3), dtype=np.uint8)
                                empty_meta = {
                                    "data_type": "image/rgb8",
                                    "width": 640,
                                    "height": 480,
                                    "shape": [480, 640, 3],
                                    "encoding": "rgb8"
                                }
                                node.send_output(cam_name, pa.array(empty_image.ravel(), type=pa.uint8()), metadata=empty_meta)
                                
                    except Exception as e:
                        print(f"[XR1_node] Error processing state_tick: {e}")
                        import traceback
                        traceback.print_exc()
                        
                elif dora_id == "stop":
                    print("[XR1_node] Stop detected, shutting down.")
                    break
                    
    except Exception as e:
        print(f"[XR1_node] Error in main loop: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        print("[XR1_node] Shutting down...")
        cleanup_resources()

if __name__ == "__main__":
    main()
