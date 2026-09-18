import asyncio
import logging
from signal import SIGINT, SIGTERM
from livekit import api, rtc
import cv2
import dora
import numpy as np
import os
from multiprocessing import Process, Queue, Event

WIDTH = os.environ.get("IMAGE_HEIGHT", 1280)
HEIGHT = os.environ.get("IMAGE_HEIGHT", 720)
FPS = os.environ.get("FPS", 30)

# ensure LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET are set


class LivekitVideoPublisher:
    def __init__(self, image_queue, room_name="my-room", url="ws://localhost:7880", camera_id=0):
        self.room_name = room_name
        self.url = url
        self.camera_id = camera_id
        self.room = None
        self.loop = None
        self.process = None
        self._stop_event = Event()
        self.image_queue = image_queue

    async def _main(self, room: rtc.Room):
        token = (
            api.AccessToken()
            .with_identity("python-publisher")
            .with_name("Python Publisher")
            .with_grants(
                api.VideoGrants(
                    room_join=True,
                    room=self.room_name,
                )
            )
            .to_jwt()
        )

        @room.on("participant_disconnected")
        def on_participant_disconnected(participant: rtc.Participant):
            logging.info(
                f"participant {participant.identity} disconnected, reason: {rtc.DisconnectReason.Name(participant.disconnect_reason)}"
            )

        logging.info("connecting to %s", self.url)
        try:
            await room.connect(self.url, token)
            logging.info("connected to room %s", room.name)
        except rtc.ConnectError as e:
            logging.error("failed to connect to the room: %s", e)
            return

        # publish a track
        source = rtc.VideoSource(WIDTH, HEIGHT)
        track = rtc.LocalVideoTrack.create_video_track("camera", source)
        options = rtc.TrackPublishOptions(
            source=rtc.TrackSource.SOURCE_CAMERA,
            simulcast=True,
            video_encoding=rtc.VideoEncoding(
                max_framerate=FPS,
                max_bitrate=3_000_000,
            ),
        )
        publication = await room.local_participant.publish_track(track, options)
        logging.info("published track %s", publication.sid)

        # Use queue publishing instead of camera
        asyncio.ensure_future(self._publish_from_queue(source))
        # asyncio.ensure_future(self.publish_camera(source, self.camera_id))

    async def _publish_from_queue(self, source: rtc.VideoSource):
        try:
            while not self._stop_event.is_set():
                try:
                    # Get image from queue with timeout
                    image = self.image_queue.get(timeout=1.0)
                    
                    # Convert BGR (OpenCV) to RGBA
                    frame_rgba = cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)
                    # Convert to bytes
                    argb_frame = frame_rgba.tobytes()
                    video_frame = rtc.VideoFrame(image.shape[1], image.shape[0], rtc.VideoBufferType.RGBA, argb_frame)
                    source.capture_frame(video_frame)

                except self.image_queue.Empty:
                    # If queue is empty, just continue
                    continue
                except Exception as e:
                    logging.error(f"Error processing image from queue: {e}")
                    continue

                await asyncio.sleep(1 / FPS)
        except Exception as e:
            logging.error(f"Error in publish_from_queue: {e}")

    async def publish_camera(self, source: rtc.VideoSource, camera_id=0):
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print(f"Cannot open camera {camera_id}")
            return

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Can't receive frame (stream end?). Exiting ...")
                    break

                # Resize to match expected size
                frame = cv2.resize(frame, (WIDTH, HEIGHT))
                # Convert BGR (OpenCV) to RGBA
                frame_rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
                # 转成bytes
                argb_frame = frame_rgba.tobytes()
                video_frame = rtc.VideoFrame(WIDTH, HEIGHT, rtc.VideoBufferType.RGBA, argb_frame)
                source.capture_frame(video_frame)

                await asyncio.sleep(1 / FPS)
        finally:
            cap.release()

    def add_image(self, image: np.ndarray):
        """Add an image to the publishing queue."""
        try:
            self.image_queue.put(image)
        except Exception as e:
            logging.error(f"Error adding image to queue: {e}")

    async def _cleanup(self):
        if self.room:
            await self.room.disconnect()
        if self.loop:
            self.loop.stop()

    def _run_async_loop(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.room = rtc.Room(loop=self.loop)

        for signal in [SIGINT, SIGTERM]:
            self.loop.add_signal_handler(signal, lambda: asyncio.ensure_future(self._cleanup()))

        asyncio.ensure_future(self._main(self.room))
        
        try:
            self.loop.run_forever()
        finally:
            self.loop.close()

    def start(self):
        """Start the video publisher in a separate process."""
        self.process = Process(target=self._run_async_loop)
        self.process.start()
        # self._run_async_loop()

    def stop(self):
        """Stop the video publisher."""
        self._stop_event.set()
        if self.process and self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.process = None

class VideoPublisherNode:
    def __init__(self, queue):
        self.node = dora.Node()
        url = os.getenv("LIVEKIT_URL", "ws://localhost:7880")
        room_name = os.getenv("LIVEKIT_ROOM_NAME", "my-room")
        self.publisher = LivekitVideoPublisher(queue, url=url, room_name=room_name)
        self.publisher.start()

    def run(self):
        try:
            for event in self.node:
                if event["type"] == "INPUT":
                    if event["id"] == "image":
                        try:
                            image = event["value"].to_numpy()
                            shape = event["metadata"]["shape"]
                            image = image.reshape(shape)
                            self.publisher.add_image(image)
                        except Exception as e:
                            print(f"Error processing image input: {e}")
                    elif event["id"] == "stop":
                        logging.info("Received stop signal")
                        self.publisher.stop()
                        break
        except Exception as e:
            logging.error(f"Error in main loop: {e}")
        finally:
            self.publisher.stop()

if __name__ == "__main__":
    image_queue = Queue(maxsize=1)
    node = VideoPublisherNode(image_queue)
    node.run()
