import asyncio
import logging
from signal import SIGINT, SIGTERM
import cv2
import numpy as np
import time
import threading
import queue
import dora
import os
from livekit import api, rtc

# ensure LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET are set

class LivekitVideoSubscriber:
    def __init__(self, room_name="my-room", url="ws://localhost:7880"):
        self.room_name = room_name
        self.url = url
        self.room = None
        self.loop = None
        self.thread = None
        self._stop_event = threading.Event()
        self.image_queue = queue.Queue(maxsize=10)
        self.topic_counter = {}
        self.lock = threading.Lock()
        self._is_running = False

    def _monitor_topics(self):
        while not self._stop_event.is_set():
            time.sleep(2)
            with self.lock:
                for topic, count in self.topic_counter.items():
                    logging.info(f"Topic '{topic}' frequency: {count/2:.1f} Hz in last 2s")
                    self.topic_counter[topic] = 0

    async def _main(self, room: rtc.Room) -> None:
        @room.on("participant_connected")
        def on_participant_connected(participant: rtc.RemoteParticipant) -> None:
            logging.info("participant connected: %s %s", participant.sid, participant.identity)

        @room.on("participant_disconnected")
        def on_participant_disconnected(participant: rtc.RemoteParticipant):
            logging.info("participant disconnected: %s %s", participant.sid, participant.identity)

        @room.on("track_subscribed")
        def on_track_subscribed(
            track: rtc.Track,
            publication: rtc.RemoteTrackPublication,
            participant: rtc.RemoteParticipant,
        ):
            logging.info("track subscribed: %s", publication.sid)
            if track.kind == rtc.TrackKind.KIND_VIDEO:
                video_stream = rtc.VideoStream(track)
                asyncio.create_task(self._process_video_frames(video_stream))
            elif track.kind == rtc.TrackKind.KIND_AUDIO:
                logging.info("Subscribed to an Audio Track")

        @room.on("data_received")
        def on_data_received(data: rtc.DataPacket):
            topic = getattr(data, "topic", "unknown")
            with self.lock:
                self.topic_counter[topic] = self.topic_counter.get(topic, 0) + 1

        token = (
            api.AccessToken()
            .with_identity("python-subscriber")
            .with_name("Python Subscriber")
            .with_grants(
                api.VideoGrants(
                    room_join=True,
                    room=self.room_name,
                )
            )
            .to_jwt()
        )

        try:
            await room.connect(self.url, token)
            logging.info("connected to room %s", room.name)
            logging.info("participants: %s", room.remote_participants)
        except Exception as e:
            logging.error(f"Failed to connect to room: {e}")
            return

    async def _process_video_frames(self, video_stream: rtc.VideoStream):
        async for frame in video_stream:
            if self._stop_event.is_set():
                break

            try:
                # Get the frame data from the VideoFrameEvent
                frame_data = frame.frame.data
                frame_data = np.frombuffer(frame_data, dtype=np.uint8)
                
                # Calculate dimensions
                width = frame.frame.width
                height = frame.frame.height
                
                # For I420 format (YUV420)
                y_size = width * height
                uv_size = (width // 2) * (height // 2)
                
                # Split the data into Y, U, and V planes
                y = frame_data[:y_size].reshape(height, width)
                u = frame_data[y_size:y_size + uv_size].reshape(height // 2, width // 2)
                v = frame_data[y_size + uv_size:].reshape(height // 2, width // 2)
                
                # Upsample U and V planes to match Y plane size
                u = cv2.resize(u, (width, height), interpolation=cv2.INTER_LINEAR)
                v = cv2.resize(v, (width, height), interpolation=cv2.INTER_LINEAR)
                
                # Merge YUV planes
                yuv = cv2.merge([y, u, v])
                
                # Convert YUV to BGR
                frame_bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
                
                # Add frame to queue
                try:
                    self.image_queue.put(frame_bgr, block=False)
                except queue.Full:
                    try:
                        self.image_queue.get_nowait()  # Remove oldest frame
                        self.image_queue.put(frame_bgr, block=False)  # Add new frame
                    except queue.Empty:
                        pass

            except Exception as e:
                logging.error(f"Error processing video frame: {e}")
                continue

    def get_frame(self):
        """Get a frame from the queue."""
        try:
            return self.image_queue.get(timeout=1.0)
        except queue.Empty:
            return None

    async def _cleanup(self):
        if self.room:
            await self.room.disconnect()
        if self.loop:
            self.loop.stop()
        self._is_running = False

    def _run_async_loop(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.room = rtc.Room(loop=self.loop)
        self._is_running = True

        # Start topic monitor in a separate thread
        monitor_thread = threading.Thread(target=self._monitor_topics, daemon=True)
        monitor_thread.start()

        for signal in [SIGINT, SIGTERM]:
            self.loop.add_signal_handler(signal, lambda: asyncio.ensure_future(self._cleanup()))

        asyncio.ensure_future(self._main(self.room))
        
        try:
            self.loop.run_forever()
        finally:
            self.loop.close()
            self._is_running = False

    def start(self):
        """Start the video subscriber in a separate thread."""
        if self._is_running:
            logging.warning("Subscriber is already running")
            return
        self.thread = threading.Thread(target=self._run_async_loop)
        self.thread.start()
        logging.info("Started video subscriber")

    def stop(self):
        """Stop the video subscriber."""
        if not self._is_running:
            logging.warning("Subscriber is not running")
            return
        logging.info("Stopping video subscriber...")
        self._stop_event.set()
        if self.thread:
            self.thread.join()
        self.thread = None
        logging.info("Video subscriber stopped")


if __name__ == "__main__":
    # logging.basicConfig(
    #     level=logging.INFO,
    #     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    #     handlers=[logging.FileHandler("subscriber.log"), logging.StreamHandler()],
    # )

    url = os.getenv("LIVEKIT_URL", "ws://localhost:7880")
    room_name = os.getenv("LIVEKIT_ROOM_NAME", "my-room")
    node = dora.Node()
    subscriber = LivekitVideoSubscriber(url=url, room_name=room_name)
    subscriber.start()

    try:
        for event in node:
            if event["type"] == "INPUT":
                if event["id"] == "stop":
                    logging.info("Received stop signal")
                    subscriber.stop()
                    break
            elif event["type"] == "OUTPUT":
                # Get frame from subscriber queue
                frame = subscriber.get_frame()
                if frame is not None:
                    # Send frame to dora output
                    node.send_output("image", frame, metadata={"shape": frame.shape})
    except Exception as e:
        logging.error(f"Error in main loop: {e}")
    finally:
        subscriber.stop()
