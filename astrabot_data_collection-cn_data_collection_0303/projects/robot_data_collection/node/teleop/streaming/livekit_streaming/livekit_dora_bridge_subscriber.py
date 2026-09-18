"""
This file is the subscriber node for LiveKit streaming.
The node subscribes to a LiveKit room and sends the video and data to the
local Dora node.

Currently only image and raw data topics are supported.

ENV variables:
    LIVEKIT_SERVER_IP - The IP address of the LiveKit server.
    LIVEKIT_SERVER_PORT - The port of the LiveKit server.
    LIVEKIT_TOKEN_PORT - The port of the LiveKit token server.
    LIVEKIT_ROOM_NAME - The name of the LiveKit room.
    LIVEKIT_IDENTITY - The identity of the LiveKit subscriber.
    LIVEKIT_TEST_MODE - Whether to run in test mode.

yaml specification:
  - id: robot_livekit_subscriber
    custom:
      source: /path/to/livekit_dora_bridge_subscriber.py
      inputs:
        stop: keyboard/esc
      outputs:
        - video_image_left
        - video_image_right
        - data_topic_1
        - data_topic_2
      envs:
        LIVEKIT_SERVER_IP: 192.168.10.13
        LIVEKIT_SERVER_PORT: 7880
        LIVEKIT_TOKEN_PORT: 5000
        LIVEKIT_ROOM_NAME: my-room
        LIVEKIT_IDENTITY: video_livekit_subscriber
"""

import asyncio
import io
from livekit import rtc
import cv2
import dora
import numpy as np
import os
from asyncio import Event, Lock
import pyarrow as pa
import requests
from loguru import logger
from robot_common.utils.dora import DoraImageCodec, RGB8

LIVEKIT_SERVER_IP: str = os.environ.get("LIVEKIT_SERVER_IP", "192.168.10.13")
LIVEKIT_SERVER_PORT: str = os.environ.get("LIVEKIT_SERVER_PORT", "7880")
LIVEKIT_TOKEN_PORT: str = os.environ.get("LIVEKIT_TOKEN_PORT", "5000")
LIVEKIT_ROOM_NAME: str = os.environ.get("LIVEKIT_ROOM_NAME", "my-room")
LIVEKIT_IDENTITY: str = os.environ.get("LIVEKIT_IDENTITY", "subscriber")
TEST_MODE = os.environ.get("LIVEKIT_TEST_MODE", "0") == "1"


class LiveKitSubscriberNode:
    """Subscriber node for LiveKit streaming.

    This node subscribes to a LiveKit room and processes the video and data streams.
    """

    def __init__(
        self,
        server_ip: str,
        server_port: str,
        token_port: str,
        identity: str,
        room_name: str,
    ):
        """
        Initialize the LiveKit subscriber node.

        Args:
            server_ip: The IP address of the LiveKit server.
            server_port: The port of the LiveKit server.
            token_port: The port of the LiveKit token server.
            identity: The identity of the LiveKit subscriber.
            room_name: The name of the LiveKit room.
        """
        self.server_ip: str = server_ip
        self.server_port: str = server_port
        self.token_port: str = token_port
        self.identity: str = identity
        self.room_name: str = room_name
        self.url: str = f"ws://{self.server_ip}:{self.server_port}"

        self.room: rtc.Room = None
        self.node: dora.Node = dora.Node()
        self.dora_lock: Lock = Lock()
        self._stop_event: Event = Event()
        self.tasks: list[asyncio.Task] = []

        self.requested_outputs = (
            self._get_requested_outputs()
        )  # requested outputs from the dataflow descriptor

    def _get_requested_outputs(self) -> set[str]:
        """Get the requested outputs from the dataflow descriptor."""
        nodes_config: list[dict] = self.node.dataflow_descriptor()["nodes"]
        print(self.node.dataflow_id)
        # TODO (CC): we might need two subscribers for the same node
        config: dict = [
            cfg
            for cfg in nodes_config
            if cfg.get("custom", {})
            .get("source")
            .endswith("livekit_dora_bridge_subscriber.py")
        ][0]
        outputs = set(config["custom"]["outputs"])
        logger.info(f"Subscribing to the following topics/channels: {outputs}")
        return outputs

    def _get_livekit_token(self) -> str:
        """
        Get a LiveKit token from the token server.
        """
        try:
            response = requests.post(
                f"http://{self.server_ip}:{self.token_port}/token",
                json={
                    "identity": self.identity,
                    "name": self.identity,
                    "ttl": 12,
                    "room": self.room_name,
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

    async def _livekit_loop(self):
        """Run the LiveKit loop."""
        try:
            logger.info(f"Connecting to {self.url}")
            self.room = rtc.Room()

            @self.room.on("track_subscribed")
            def on_track_subscribed(
                track: rtc.Track,
                publication: rtc.RemoteTrackPublication,
                participant: rtc.RemoteParticipant,
            ):
                if (
                    track.kind != rtc.TrackKind.KIND_VIDEO
                    or publication.name not in self.requested_outputs
                ):
                    return

                video_stream = rtc.VideoStream(track)
                self.tasks.append(
                    asyncio.create_task(
                        self._process_video_stream(publication.name, video_stream)
                    )
                )
                logger.info(
                    f"Subscribed to video stream: {publication.sid} {publication.name}"
                )

            @self.room.on("data_received")
            def on_data_received(data_packet: rtc.DataPacket):
                if data_packet.topic not in self.requested_outputs:
                    return

                async def send_data(data: rtc.DataPacket):
                    try:
                        data_pa: pa.array = pa.array(
                            np.load(io.BytesIO(data_packet.data), allow_pickle=False)
                        )
                        async with self.dora_lock:
                            self.node.send_output(data_packet.topic, data_pa)
                    except Exception as e:
                        logger.error(f"Error processing VR data: {e}")

                self.tasks.append(asyncio.create_task(send_data(data_packet)))

            logger.info("Getting token")
            token = self._get_livekit_token()
            logger.info(f"Token: {token}")
            await self.room.connect(self.url, token)
            logger.info(f"Connected to room {self.room.name}")

            # wait for the stop event
            while not self._stop_event.is_set():
                await asyncio.sleep(1)

            await self.room.disconnect()

        except Exception as e:
            logger.error(f"Error in livekit loop: {e}")
            raise e

    async def _process_video_stream(self, topic: str, video_stream: rtc.VideoStream):
        """Event loop to process video stream"""
        frame_count = 0
        last_fps_time = asyncio.get_event_loop().time()

        async for frame in video_stream:
            if self._stop_event.is_set():
                break

            # Update FPS calculation
            frame_count += 1
            current_time = asyncio.get_event_loop().time()
            if current_time - last_fps_time >= 1.0:  # Log FPS every second
                fps = frame_count / (current_time - last_fps_time)
                logger.info(f"FPS for {topic}: {fps:.2f}")
                frame_count = 0
                last_fps_time = current_time

            logger.warning(f"frame timestamp: {frame.timestamp_us}")
            try:
                frame_as_rgba = frame.frame.convert(rtc.VideoBufferType.RGBA)
                frame_rgb = cv2.cvtColor(
                    np.array(frame_as_rgba.data).reshape(
                        frame_as_rgba.height, frame_as_rgba.width, 4
                    ),
                    cv2.COLOR_RGBA2RGB,
                )
            except Exception as e:
                logger.error(f"Error processing video frame: {type(e)}: {e}")
                continue

            try:
                data, meta = DoraImageCodec.encode_array(
                    frame_rgb, RGB8(), src_color_format="rgb"
                )
                async with self.dora_lock:
                    self.node.send_output(topic, data, metadata=meta)
                # logger.debug(f"Sent video frame to {topic}")

            except Exception as e:
                logger.error(f"Error sending video frame to {topic}: {type(e)}: {e}")
                continue

    async def run(self):
        """Run the node."""
        logger.info(f"Starting {self.__class__.__name__}")
        self.tasks.append(asyncio.create_task(self._livekit_loop()))
        while not self._stop_event.is_set():
            # NOTE: yield to the event loop to avoid blocking the main thread
            # since we only need to handle stop which is not quite urgent
            await asyncio.sleep(0.5)
            # non-blocking call to get the next event
            async with self.dora_lock:
                event = self.node.next(timeout=0)
            if event["type"] != "INPUT":
                continue
            match event["id"]:
                case "stop":
                    logger.info(f"Stopping {self.__class__.__name__}")
                    self._stop_event.set()
                    break
                case _:
                    logger.warning(f"Unknown event: {event}")

        logger.info("Waiting for livekit tasks to finish")
        await asyncio.gather(*self.tasks)


if __name__ == "__main__":
    node = LiveKitSubscriberNode(
        server_ip=LIVEKIT_SERVER_IP,
        server_port=LIVEKIT_SERVER_PORT,
        token_port=LIVEKIT_TOKEN_PORT,
        identity=LIVEKIT_IDENTITY,
        room_name=LIVEKIT_ROOM_NAME,
    )
    asyncio.run(node.run())
