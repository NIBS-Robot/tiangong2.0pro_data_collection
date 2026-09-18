

import os
import cv2
import numpy as np
import pyarrow as pa
from dora import Node


import sys
sys.path.append("..")
# from utils.utils import track_frequency
from robot_common.utils.dora import DoraImageCodec, RGB8



class AstrabotWebcamFisheyeNode:
    def __init__(self):
        self.camera_id = os.getenv("CAMERA_ID", "/dev/video0")
        self.camera_id = self.camera_id if isinstance(self.camera_id, str) and self.camera_id.startswith("/dev/") else int(self.camera_id)
        self.camera_width = int(os.getenv("IMAGE_WIDTH", 640))
        self.camera_height = int(os.getenv("IMAGE_HEIGHT", 480))
        self.fps = int(os.getenv("FPS", 30))
        self.visualize = bool(int(os.getenv("VISUALIZE", "0")))
        # self._debug = bool(int(os.getenv("DEBUG", 0)))

        self.video_capture = None
        self.node = None
        self.font = cv2.FONT_HERSHEY_SIMPLEX

        cv2.setNumThreads(1)


    def setup(self):
        if not self.setup_camera():
            print("[astrabot_camera_fisheye_node] camera initialization failed")
            return False
        
        self.node = Node()
        print("[astrabot_camera_fisheye_node] node initialized")
        return True


    def setup_camera(self):
        self.video_capture = cv2.VideoCapture(self.camera_id)

        try:
            self.video_capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
            self.video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_width)
            self.video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_height)
            self.video_capture.set(cv2.CAP_PROP_FPS, self.fps)
        except Exception as e:
            print(f"[astrabot_camera_fisheye_node] camera setup error: {e}")

        fourcc = self.video_capture.get(cv2.CAP_PROP_FOURCC)
        fourcc_str = "".join([chr((int(fourcc) >> 8 * i) & 0xFF) for i in range(4)])

        actual_fps = self.video_capture.get(cv2.CAP_PROP_FPS)
        actual_width = self.video_capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = self.video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)

        print(f"[astrabot_camera_fisheye_node] camera ID: {self.camera_id}, fps: {actual_fps}, resolution: {actual_width} x {actual_height}")
        return self.video_capture.isOpened()


    def process_frame(self, frame):
        if frame is None:
            frame = np.zeros((self.camera_height, self.camera_width, 3), dtype=np.uint8)
            cv2.putText(frame, f"No Webcam was found at index {self.camera_id}",
                (int(30), int(30)), self.font, 0.75, (255, 255, 255), 2, 1)
            return frame, frame

        # frame = frame[:, :, [2, 1, 0]]

        if frame.shape[1] > 640:
            center_x, center_y = frame.shape[1] // 2, frame.shape[0] // 2
            crop_width, crop_height = int(frame.shape[1] * 0.85), int(frame.shape[0] * 0.85)

            cropped_frame = frame[
                center_y - crop_height // 2:center_y + crop_height // 2,
                center_x - crop_width // 2:center_x + crop_width // 2
            ]

            resized_frame = cv2.resize(cropped_frame, (640, 480))
            return frame, resized_frame
        else:
            return frame, frame


    def cleanup(self):
        if self.video_capture is not None:
            self.video_capture.release()

        if self.visualize:
            cv2.destroyAllWindows()

        print("[astrabot_camera_fisheye_node] camera released")


    def run(self):
        try:
            for event in self.node:
                if event["id"] == "stop":
                    break

                ret, frame = self.video_capture.read()
                # if self._debug:
                #     track_frequency(f"fisheyecam_{self.camera_id}", print_interval=5.0)

                if ret:
                    original_frame, processed_frame = self.process_frame(frame)
                else:
                    empty_frame = np.zeros((self.camera_height, self.camera_width, 3), dtype=np.uint8)
                    cv2.putText(empty_frame, f"No Webcam was found at index {self.camera_id}",
                        (int(30), int(30)), self.font, 0.75, (255, 255, 255), 2, 1)
                    original_frame = empty_frame
                    processed_frame = empty_frame

                # print(f"camera_id: {self.camera_id}", f"processed_frame: {processed_frame.shape}")
                image, meta = DoraImageCodec.encode_array(
                    processed_frame, encoding=RGB8(), src_color_format="bgr"
                )
                self.node.send_output("image", image, metadata=meta)
                
                if self.visualize:
                    display_frame = processed_frame if processed_frame.shape[1] <= 640 else original_frame
                    cv2.imshow(str(self.camera_id), display_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            self.cleanup()


def main():
    webcam_node = AstrabotWebcamFisheyeNode()
    if not webcam_node.setup():
        return
    webcam_node.run()


if __name__ == "__main__":
    main()