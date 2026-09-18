"""
This module contains the LivekitVideoPublisher class, which is used to publish video and data to a Livekit room.
Currently only image and raw data topics are supported.

ENVIRONMENT VARIABLES:
    FPS: The FPS of the video.
    LIVEKIT_SERVER_IP: The IP address of the Livekit server.
    LIVEKIT_SERVER_PORT: The port of the Livekit server.
    LIVEKIT_TOKEN_PORT: The port of the Livekit token server.
    LIVEKIT_ROOM_NAME: The name of the Livekit room.
    LIVEKIT_IDENTITY: The identity of the Livekit publisher.
    TEST_MODE: Whether to run in test mode.

yaml specification:
  - id: robot_livekit_publisher
    custom:
      source: /path/to/livekit_dora_bridge_publisher.py
      inputs:
        stop: keyboard/esc
        video_image_left: stereo_camera/fake_stereo_left
        video_image_right: stereo_camera/fake_stereo_right
        data_topic_1: data_topic_1
        data_topic_2: data_topic_2
      envs:
        FPS: 30
        LIVEKIT_SERVER_IP: 192.168.10.13
        LIVEKIT_SERVER_PORT: 7880
        LIVEKIT_TOKEN_PORT: 5000
        LIVEKIT_ROOM_NAME: my-room
        LIVEKIT_IDENTITY: video_livekit_publisher
"""

from signal import SIGINT, SIGTERM
import asyncio
from livekit import rtc
import cv2
import dora
import os
from multiprocessing import Process, Event
from aioprocessing import AioQueue
import requests
from loguru import logger
from robot_common.utils.dora import DoraImageCodec
import numpy as np
from PIL import Image
import io
import time

BUFFER_FPS: int = int(os.environ.get("FPS", 30))
LIVEKIT_SERVER_IP: str = os.environ.get("LIVEKIT_SERVER_IP", "192.168.10.13")
LIVEKIT_SERVER_PORT: str = os.environ.get("LIVEKIT_SERVER_PORT", "7880")
LIVEKIT_TOKEN_PORT: str = os.environ.get("LIVEKIT_TOKEN_PORT", "5000")
LIVEKIT_ROOM_NAME: str = os.environ.get("LIVEKIT_ROOM_NAME", "my-room")
LIVEKIT_IDENTITY: str = os.environ.get("LIVEKIT_IDENTITY", "publisher")
TEST_MODE = os.environ.get("LIVEKIT_TEST_MODE", "0") == "1"


class LiveKitPublisher:
    def __init__(self, room_name="my-room", url="ws://localhost:7880"):
        self.room_name = room_name
        self.url = url
        self.room = None
        self.process = None
        self._stop_event = Event()
        self.buffer_queue: AioQueue = AioQueue()
        self.test_mode = False
        self.video_sources: dict[str, rtc.VideoSource] = {}
        self.fps_tracking: dict[str, dict] = {}  # topic -> {frame_count, last_time}

    async def _main(self, room: rtc.Room):
        token = self.get_livekit_token()

        @room.on("participant_disconnected")
        def on_participant_disconnected(participant: rtc.Participant):
            logger.info(
                f"participant {participant.identity} disconnected, reason: {rtc.DisconnectReason.Name(participant.disconnect_reason)}"
            )

        logger.info(f"connecting to {self.url}")
        try:
            await room.connect(self.url, token)
            logger.info(f"connected to room {room.name}")
        except rtc.ConnectError as e:
            logger.error(f"failed to connect to the room: {e}")
            return

        # publish a track
        while not self._stop_event.is_set():
            try:
                event = await self.buffer_queue.coro_get()
                match event["handler"]:
                    case "video":
                        publication_topic = event["id"]
                        image: Image.Image = DoraImageCodec.decode(event)
                        await self._try_init_video_source(publication_topic, image)

                        self._publish_video(publication_topic, image)
                    case "data":
                        event_value = event["value"].to_numpy(zero_copy_only=False)
                        asyncio.create_task(
                            self._publish_data(event["id"], room, event_value)
                        )
                    case _:
                        logger.warning(f"Received unknown input event: {event['id']}")
            except Exception as e:
                logger.error(f"Error in livekit loop: {type(e)}: {e}")
                continue

    async def _try_init_video_source(self, publication_topic: str, image: Image.Image):
        if publication_topic in self.video_sources.keys():
            return

        try:
            source = rtc.VideoSource(image.width, image.height)
            self.video_sources[publication_topic] = source
            track = rtc.LocalVideoTrack.create_video_track(publication_topic, source)
            options = rtc.TrackPublishOptions(
                source=rtc.TrackSource.SOURCE_CAMERA,
                simulcast=True,
                video_encoding=rtc.VideoEncoding(
                    max_framerate=BUFFER_FPS,
                    max_bitrate=3_000_000,
                ),
            )
            logger.info(f"Attempting to publish track for {publication_topic}")
            publication = await self.room.local_participant.publish_track(
                track, options
            )
            logger.info(
                f"Successfully published track {publication.name} with SID {publication.sid}"
            )
        except Exception as e:
            logger.error(f"Error publishing track for {publication_topic}: {e}")
            raise e

    def _publish_video(self, publication_topic: str, image: Image.Image):
        """
        Publish a video frame to the video source. Note that this function is asynchronous.

        Args:
            publication_topic (str): The topic of the publication.
            image (Image.Image): The image to publish.
        """
        try:
            # logger.info(f"publication_topic: {publication_topic}")
            frame_rgba = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2RGBA)
            argb_frame = frame_rgba.tobytes()
            video_frame = rtc.VideoFrame(
                image.width,
                image.height,
                rtc.VideoBufferType.RGBA,
                argb_frame,
            )

            # Update FPS tracking
            current_time = time.time()
            if publication_topic not in self.fps_tracking:
                self.fps_tracking[publication_topic] = {
                    "frame_count": 0,
                    "last_time": current_time,
                }

            self.fps_tracking[publication_topic]["frame_count"] += 1

            # Check if a second has passed
            if current_time - self.fps_tracking[publication_topic]["last_time"] >= 1.0:
                fps = self.fps_tracking[publication_topic]["frame_count"] / (
                    current_time - self.fps_tracking[publication_topic]["last_time"]
                )
                logger.info(f"Publishing FPS for {publication_topic}: {fps:.2f}")
                self.fps_tracking[publication_topic]["frame_count"] = 0
                self.fps_tracking[publication_topic]["last_time"] = current_time

            self.video_sources[publication_topic].capture_frame(video_frame)
            if self.test_mode:
                logger.info(f"[TEST] Sent frame for topic {publication_topic}")
        except Exception as e:
            logger.error(
                f"Error in _publish_video for topic {publication_topic}: {type(e)}: {e}"
            )

    async def _publish_data(
        self, publication_topic: str, room: rtc.Room, data: np.ndarray
    ):
        """
        Publish data to the room. Note that this function is asynchronous.

        Args:
            publication_topic (str): The topic of the publication.
            room (rtc.Room): The room to publish the data to.
            data (str): The data to publish.
        """
        # logger.debug(f"Publishing data for {publication_topic}: {data.shape}")

        # Convert numpy array to bytes
        buffer = io.BytesIO()
        np.save(buffer, data)
        arr_bytes = buffer.getvalue()

        await room.local_participant.publish_data(arr_bytes, topic=publication_topic)

    def get_livekit_token(self) -> str:
        """
        Get a LiveKit token from the token server.
        """
        try:
            response = requests.post(
                f"http://{LIVEKIT_SERVER_IP}:{LIVEKIT_TOKEN_PORT}/token",
                json={
                    "identity": LIVEKIT_IDENTITY,
                    "name": LIVEKIT_IDENTITY,
                    "ttl": 12,
                    "room": LIVEKIT_ROOM_NAME,
                },
            )
            if response.status_code == 200:
                return response.json()["token"]
            else:
                print(f"Failed to get token: {response.text}")
                return None
        except Exception as e:
            print(f"Error getting token: {e}")
            return None

    def _run_async_loop(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.room = rtc.Room(loop=self.loop)
        for signal in [SIGINT, SIGTERM]:
            self.loop.add_signal_handler(
                signal, lambda: asyncio.ensure_future(self._cleanup())
            )
        asyncio.ensure_future(self._main(self.room))

        while not self._stop_event.is_set():
            self.loop.run_until_complete(asyncio.sleep(0.5))
        self.loop.close()

    def start(self):
        """Start the video publisher in a separate process."""
        self.process = Process(target=self._run_async_loop)
        self.process.start()

    def stop(self):
        """Stop the video publisher."""
        self._stop_event.set()
        if self.process and self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.process = None


class LiveKitPublisherNode:
    def __init__(self):
        self.node = dora.Node()
        url = f"ws://{LIVEKIT_SERVER_IP}:{LIVEKIT_SERVER_PORT}"
        self.publisher = LiveKitPublisher(url=url, room_name=LIVEKIT_ROOM_NAME)
        self.publisher.start()

    async def run(self):
        try:
            for event in self.node:
                if event["type"] == "INPUT":
                    # Check if the event ID is in our image topics list
                    event_id = event["id"]
                    event_value = event["value"]
                    event_metadata = event["metadata"]
                    if event_id == "stop":
                        logger.info("Received stop signal")
                        self.publisher.stop()
                        break

                    handler: str = ""
                    # DEPRECATED: first check is deprecated
                    # TODO: we should handle all the data type in the metadata
                    if event_id.startswith("video") or event_metadata.get(
                        "data_type", ""
                    ).startswith("image/"):
                        handler = "video"
                    elif event_id.startswith("data_"):
                        handler = "data"
                    else:
                        logger.warning(f"Received unknown input event: {event_id}")
                        continue

                    await self.publisher.buffer_queue.coro_put(
                        {
                            "type": "INPUT",
                            "id": event_id,
                            "value": event_value,
                            "metadata": event_metadata,
                            "handler": handler,
                        }
                    )
        except Exception as e:
            logger.error(f"Error in main loop: {e}")
        finally:
            self.publisher.stop()


if __name__ == "__main__":
    try:
        node = LiveKitPublisherNode()
        asyncio.run(node.run())
    except Exception as e:
        logger.error(f"Failed to start node: {e}")
        exit(1)
