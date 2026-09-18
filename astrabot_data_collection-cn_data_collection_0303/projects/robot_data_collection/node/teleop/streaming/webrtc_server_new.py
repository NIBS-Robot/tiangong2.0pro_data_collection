import asyncio
import json
import os
import time
import numpy as np
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaPlayer, MediaRelay
from robot_data_collection.node.teleop.streaming.media_tracks.video_track import DoraVideoStreamTrack
from robot_data_collection.node.teleop.streaming.media_tracks.audio_track import DoraAudioStreamTrack
from robot_data_collection.node.teleop.streaming.media_tracks.media_soure import NumpyIOSource
from aiortc.mediastreams import MediaStreamError 
import multiprocessing
ROOT = os.path.dirname(os.path.abspath(__file__))

class WebRTCServer:
    def __init__(self, host='0.0.0.0', port=8080, channels=["video"], shared={"video": multiprocessing.Queue(maxsize=5)}):
        self.host = host
        self.port = port
        self.channels = channels
        self.pcs = {}
        self._active_tracks = {}

        self.numpy_source = {}
        self.relay = {}
        self.frame_consumer_thread = {}

        self.close_event = asyncio.Event()
        self.started_event = asyncio.Event()
        self.shared = shared

        # self._frame_buffers = {"video": None, "depth": None, "mask": None}
        print("Created WebRTCServer")

    async def offer(self, request):
        params = await request.json()
        offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])
        
        pc = RTCPeerConnection()
        pc_id = str(id(pc))
        # print(f"[WebRTC] New peer connection created: {pc_id}")
        self.pcs[pc_id] = pc
        self._active_tracks[pc_id] = {}
        self.relay[pc_id] = {}
        self.frame_consumer_thread[pc_id] = {}

        @pc.on("connectionstatechange")
        async def on_connectionstatechange():
            print(f"[WebRTC] [{pc_id}] Connection state changed to: {pc.connectionState}")
            if pc.connectionState in ["closed", "failed", "disconnected"]:
                await self._cleanup_connection(pc_id)

        @pc.on("iceconnectionstatechange")
        async def on_iceconnectionstatechange():
            print(f"[WebRTC] [{pc_id}] ICE connection state changed to: {pc.iceConnectionState}")
            if pc.iceConnectionState == "failed":
                await self._cleanup_connection(pc_id)

        @pc.on("icecandidate")
        def on_icecandidate(candidate):
            if candidate and ":" in candidate.address:
                return False
            return True
        
        @pc.on("track")
        def on_track(track):
            print(f"Receiving track: {track.kind}")
            if track.kind == "audio":
                print(f"[WebRTC] [{pc_id}] audio track received")
                asyncio.create_task(self.process_audio(track))
                
        # Create a new video track for this connection
        if "video" in self.channels:
            self.create_track_for_channel(pc_id, "video")

        if "stereo" in self.channels:
            self.create_track_for_channel(pc_id, "stereo_left_image")
            self.create_track_for_channel(pc_id, "stereo_right_image")

        if "depth" in self.channels:
            self.create_track_for_channel(pc_id, "video")
            self.create_track_for_channel(pc_id, "depth")

        if "audio" in self.channels:
            self.create_track_for_channel(pc_id, "audio", type="audio")
        
        @pc.on("datachannel")
        def on_datachannel(channel):
            print(f"[WebRTC] [{pc_id}] DataChannel created - label={channel.label}")
            self._active_tracks[pc_id]["datachannel"] = channel
            
            @channel.on("open")
            async def on_open():
                print(f"[WebRTC] [{pc_id}] DataChannel is open!")
                # await channel.send("Hello from server!")

            @channel.on("message")
            def on_message(message):
                print(f"[WebRTC] [{pc_id}] Received from client: {message}")
                self.shared["datachannel_received"].put(message)
                # channel.send(f"Server echo: {message}")

            @channel.on("close")
            def on_close():
                print(f"[WebRTC] [{pc_id}] DataChannel closed")
                self._active_tracks[pc_id]["datachannel"].close()

        await pc.setRemoteDescription(offer)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        
        return web.Response(
            content_type="application/json",
            text=json.dumps({
                "sdp": pc.localDescription.sdp,
                "type": pc.localDescription.type
            })
        )
    
    def create_track_for_channel(self, pc_id: int, channel: str, type="video"):
        if type == "video":
            pc = self.pcs[pc_id]
            video_track = DoraVideoStreamTrack()
            self._active_tracks[pc_id][channel] = video_track
            # print(f"[WebRTC] [{pc_id}] Adding video track")
            if self.relay[pc_id].get(channel) is None:
                self.relay[pc_id][channel] = MediaRelay()
            pc.addTrack(self.relay[pc_id][channel].subscribe(
                self._active_tracks[pc_id][channel]))
            print(f"[WebRTC] [{pc_id}] Video track added for {channel} channel")

            self.frame_consumer_thread[pc_id][channel] = asyncio.create_task(
                self.get_frames(channel)
            )
        elif type == "audio":
            # TODO: AUDIO TRACK TESTING.
            pc = self.pcs[pc_id]
            audio_track = DoraAudioStreamTrack()
            self._active_tracks[pc_id][channel] = audio_track
            # print(f"[WebRTC] [{pc_id}] Adding video track")
            if self.relay[pc_id].get(channel) is None:
                self.relay[pc_id][channel] = MediaRelay()
            pc.addTrack(self.relay[pc_id][channel].subscribe(
                self._active_tracks[pc_id][channel]))
            print(f"[WebRTC] [{pc_id}] Audio track added for {channel} channel")

            self.frame_consumer_thread[pc_id][channel] = asyncio.create_task(
                self.get_frames(channel)
            )

    def create_local_tracks(self, pc_id, channel, width=640, height=480, fps=30):
        if self._active_tracks[pc_id][channel] is None:
            self._active_tracks[pc_id][channel] = NumpyIOSource(width=width, height=height, fps=fps)
            self.frame_consumer_thread[pc_id][channel] = asyncio.create_task(
                self.get_frames(channel)
            )
            self._active_tracks[pc_id][channel].stop_event = self.close_event
        
        player = MediaPlayer(
            self._active_tracks[pc_id][channel],
            format='rawvideo',
            options={
                'pixel_format': 'rgb24',
                'video_size': '640x480',
                'framerate': '30'
            }
        )
        if self.relay[pc_id][channel] is None:
            self.relay[pc_id][channel] = MediaRelay()
            
        return self.relay[pc_id][channel].subscribe(player.video)
    
    async def get_frames(self, channels):
        """
        Continuously produce frames and add them to the numpy source.
        Replace the frame generation with your actual NPY RGB image source.
        """
        while not self.close_event.is_set():
            try:
                if self.shared[channels] and not self.shared[channels].empty():
                    frame = self.shared[channels].get_nowait()
                    for _, tracks in list(self._active_tracks.items()):  # update before relay
                        tracks[channels].update_frame(frame)
                await asyncio.sleep(0.01)  # higher than source fps to avoid buffer overflow
            except Exception as e:
                print(f"Error producing frames: {e}")
                await asyncio.sleep(0.1)
    
    async def index(self, request):
        homepage = "index.html" if self.channels == ["video"] else "index_depth.html"
        content = open(os.path.join(ROOT, homepage), "r").read()
        return web.Response(content_type="text/html", text=content)
    
    async def javascript(self, request):
        javascript = "client.js" if self.channels == ["video"] else "client_depth.js"
        content = open(os.path.join(ROOT, javascript), "r").read()
        return web.Response(content_type="application/javascript", text=content)
    
    async def _cleanup_connection(self, pc_id):
        try:
            tracks = self._active_tracks.get(pc_id, {})
            for label, track in tracks.items():
                if hasattr(track, "stop"):
                    print(f"[WebRTC] Stopping track {label} for {pc_id}")
                    track.stop()

            if pc_id in self.relay:
                for channel, relay in self.relay[pc_id].items():
                    if hasattr(relay, 'stop'):
                        relay.stop()
                self.relay.pop(pc_id, None)

            if pc_id in self.frame_consumer_thread:
                for channel, task in self.frame_consumer_thread[pc_id].items():
                    if not task.done():
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass
                self.frame_consumer_thread.pop(pc_id, None)

            if pc_id in self.pcs:
                pc = self.pcs[pc_id]
                if pc.connectionState != "closed":
                    await pc.close()
                self.pcs.pop(pc_id, None)

            self._active_tracks.pop(pc_id, None)

            print(f"[WebRTC] Cleaned up connection {pc_id}")

        except Exception as e:
            print(f"Error during cleanup of connection {pc_id}: {e}")

    async def close(self):
        print("[WebRTC] Closing all connections...")
        self.app.shutdown()
        for pc_id in list(self.pcs.keys()):
            await self._cleanup_connection(pc_id)
        print("[WebRTC] All connections closed")

    async def on_shutdown(self, app):
        print("[WebRTC] Server shutting down...")
        self.close_event.set()
        for channel, queue in self.shared.items():
            if hasattr(queue, 'close'):
                queue.close()
            while not queue.empty():
                queue.get_nowait()
        print("[WebRTC] Server shutdown complete")

    def run(self):
        self.app = web.Application()
        self.app.on_shutdown.append(self.on_shutdown)
        self.app.router.add_get("/", self.index)
        self.app.router.add_get("/client.js", self.javascript)
        self.app.router.add_post("/offer", self.offer)
        web.run_app(self.app, host=self.host, port=self.port)

    async def process_audio(self, track):
        while True:
            try:
                audio_frame = await track.recv()
                np_data = audio_frame.to_ndarray().astype(np.int16)
                np_data = np_data.T
                np_data = np.ascontiguousarray(np_data)
                
                frame = {
                    "frame": np_data.flatten(),
                    "shape": np_data.shape,
                    "sample_rate": audio_frame.sample_rate,
                    "channels": np_data.shape[1] if len(np_data.shape) > 1 else 1,
                    "timestamp": time.time()
                }
                self.shared["mic_received"].put(frame)
                
            except MediaStreamError:
                print("Audio stream ended")
                break
            except Exception as e:
                print(f"Error processing audio: {e}")
                print(f"Error details: {str(e)}")
                break

if __name__ == "__main__":
    server = WebRTCServer()
    server.run()

