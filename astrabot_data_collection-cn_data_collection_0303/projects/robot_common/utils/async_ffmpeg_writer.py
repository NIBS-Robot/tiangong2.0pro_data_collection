import subprocess
import numpy as np


class VideoEncoder:
    def __init__(self, width, height, fps=30, codec="libx264", preset="fast"):
        self.width = width
        self.height = height
        self.fps = fps
        self.codec = codec
        self.preset = preset

        # Build ffmpeg command
        cmd = [
            "ffmpeg",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:",
            "-f",
            "mp4",
            "-vcodec",
            codec,
            "-preset",
            preset,
            "-y",  # Overwrite output
            "pipe:",
        ]

        # Start ffmpeg process
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,  # Unbuffered
        )

    def send_frame(self, image: np.ndarray):
        """
        Send a single image/frame to the encoder.
        """
        if image.shape[1] != self.width or image.shape[0] != self.height:
            raise ValueError("Image size does not match encoder settings.")
        self.process.stdin.write(image.tobytes())

    def get_encoded_bytes(self, chunk_size=4096):
        """
        Retrieve encoded bytes from the encoder output.
        """
        return self.process.stdout.read(chunk_size)

    def close(self):
        """
        Close the encoder process cleanly.
        """
        self.process.stdin.close()
        self.process.wait()


if __name__ == "__main__":
    # Example usage:
    encoder = VideoEncoder(width=640, height=480, fps=30)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)  # Example frame
    encoder.send_frame(frame)  # frame: np.ndarray from OpenCV
    encoded_bytes = encoder.get_encoded_bytes(1)
    encoder.close()
    import ipdb

    ipdb.set_trace()
