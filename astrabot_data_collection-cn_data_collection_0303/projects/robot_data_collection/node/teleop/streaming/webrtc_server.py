import asyncio
import json
import os
import time
import numpy as np
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription
from robot_data_collection.node.teleop.streaming.media_tracks.video_track import DoraVideoStreamTrack
from robot_data_collection.node.teleop.streaming.media_tracks.audio_track import DoraAudioStreamTrack
from aiortc.mediastreams import MediaStreamError 
ROOT = os.path.dirname(os.path.abspath(__file__))


class WebRTCServer:
    def __init__(self, host='0.0.0.0', port=8080, channels=["video", "audio", "data"], shared=None):
        self.host = host
        self.port = port
        self.channels = channels
        self.pcs = {}
        self._active_tracks = {}

        self.close_event = asyncio.Event()
        self.started_event = asyncio.Event()
        self.shared = shared
        print("Created WebRTCServer")

    async def offer(self, request):
        params = await request.json()

        offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])
        
        pc = RTCPeerConnection()
        pc_id = str(id(pc))
        self.pcs[pc_id] = pc
        self._active_tracks[pc_id] = {}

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

        @pc.on("track")
        def on_track(track):
            print(f"Receiving track: {track.kind}")
            if track.kind == "audio":
                print(f"[WebRTC] [{pc_id}] audio track received")
                asyncio.create_task(self.process_audio(pc_id, track))
                
                
        # Create a new video track for this connection
        if "video" in self.channels:
            video_track = DoraVideoStreamTrack()
            self._active_tracks[pc_id]["video"] = video_track
            print(f"[WebRTC] [{pc_id}] Adding video track")
            pc.addTrack(self._active_tracks[pc_id]["video"])
            print(f"[WebRTC] [{pc_id}] Video track added")
            
        if "depth" in self.channels:
            video_track = DoraVideoStreamTrack()
            self._active_tracks[pc_id]["video"] = video_track
            print(f"[WebRTC] [{pc_id}] Adding video track")
            pc.addTrack(self._active_tracks[pc_id]["video"])
            print(f"[WebRTC] [{pc_id}] Video track added")
            
            depth_video_track = DoraVideoStreamTrack()
            self._active_tracks[pc_id]["depth"] = depth_video_track
            print(f"[WebRTC] [{pc_id}] Adding depth video track")
            pc.addTrack(self._active_tracks[pc_id]["depth"])
            print(f"[WebRTC] [{pc_id}] Depth video track added")
        
        if "stereo" in self.channels:
            stereo_left_image_track = DoraVideoStreamTrack()
            self._active_tracks[pc_id]["stereo_left_image"] = stereo_left_image_track
            print(f"[WebRTC] [{pc_id}] Adding stereo left image track")
            pc.addTrack(self._active_tracks[pc_id]["stereo_left_image"])
            print(f"[WebRTC] [{pc_id}] Stereo left image track added")
            
            stereo_right_image_track = DoraVideoStreamTrack()
            self._active_tracks[pc_id]["stereo_right_image"] = stereo_right_image_track
            print(f"[WebRTC] [{pc_id}] Adding stereo right image track")
            pc.addTrack(self._active_tracks[pc_id]["stereo_right_image"])
            print(f"[WebRTC] [{pc_id}] Stereo right image track added")
        
        if "audio" in self.channels:
            audio_track = DoraAudioStreamTrack()
            self._active_tracks[pc_id]["audio"] = audio_track
            print(f"[WebRTC] [{pc_id}] Adding audio track")
            pc.addTrack(self._active_tracks[pc_id]["audio"])
            print(f"[WebRTC] [{pc_id}] Audio track added")
        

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
    
    async def index(self, request):
        content = open(os.path.join(ROOT, "index.html"), "r").read()
        return web.Response(content_type="text/html", text=content)
    
    async def javascript(self, request):
        content = open(os.path.join(ROOT, "client.js"), "r").read()
        return web.Response(content_type="application/javascript", text=content)
    
    async def run(self):
        app = web.Application()
        app.router.add_get("/", self.index)
        app.router.add_get("/client.js", self.javascript)
        app.router.add_post("/offer", self.offer)
        
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, self.host, self.port)
        
        try:
            await site.start()
            print(f"Server running at http://{self.host}:{self.port}")
            self.started_event.set()
            
            while not self.close_event.is_set() and not self.shared["stop"].is_set():
                for track_shared_key in self.shared.keys():
                    self.update_frame_data(track_shared_key)
                await asyncio.sleep(0.01)
        finally:
            await self.close()
            
    def update_frame_data(self, frame_name: str):
        #TODO: use a better way to handle different datachannel, now only "datachannel" is handled.
        try:
            if frame_name == "stop":
                return
            if self.shared[frame_name] and not self.shared[frame_name].empty():
                frame = self.shared[frame_name].get_nowait() 
                # print(f"Updating {frame_name} {frame.shape}")
                if frame is not None:
                    for pc_id, tracks in list(self._active_tracks.items()):
                        # print(f"Updating {frame_name} in {tracks.keys()}")
                        if pc_id in self.pcs and self.pcs[pc_id].connectionState == "connected":
                            if frame_name in ["datachannel", "asr_voice_text"]:
                                tracks["datachannel"].send(frame)
                            elif frame_name in ["mic_received"]:  # data that are not handle by media track.
                                pass
                            else:
                                tracks[frame_name].update_frame(frame)
        except Exception as e:
            print(f"Error updating {frame_name}: {e}")
            
    async def _cleanup_connection(self, pc_id):
        """Clean up a single connection and its resources."""
        try:
            # 停止所有 Track
            tracks = self._active_tracks.get(pc_id, {})
            for label, track in tracks.items():
                if hasattr(track, "stop"):
                    print(f"[WebRTC] Stopping track {label} for {pc_id}")
                    track.stop()

            # 关闭 RTCPeerConnection
            if pc_id in self.pcs:
                pc = self.pcs[pc_id]
                if pc.connectionState != "closed":
                    await pc.close()
                self.pcs.pop(pc_id, None)

            self._active_tracks.pop(pc_id, None)

            print(f"[WebRTC] Cleaned up connection {pc_id}")
            print(f"[WebRTC] Active connections remaining: {len(self.pcs)}")

        except Exception as e:
            print(f"Error during cleanup of connection {pc_id}: {e}")

    async def close(self):
        """Clean up all connections when server shuts down."""
        for pc_id in list(self.pcs.keys()):
            await self._cleanup_connection(pc_id)

    async def process_audio(self, pc_id, track):
        while True:
            if pc_id in self.pcs and self.pcs[pc_id].connectionState == "connected":
                try:
                    audio_frame = await track.recv()
                    np_data = audio_frame.to_ndarray().astype(np.int16)
                    np_data = np_data.T  # (samples, channels)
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
                    # Send empty frame when stream ends
                    empty_frame = {
                        "frame": np.zeros(1920, dtype=np.int16),  # 20ms of silence at 48kHz
                        "shape": (1, 1920),
                        "sample_rate": 48000,
                        "channels": 1,
                        "timestamp": time.time()
                    }
                    self.shared["mic_received"].put(empty_frame)
                    break
                except Exception as e:
                    print(f"Error processing audio: {e}")
                    print(f"Error details: {str(e)}")
                    # Send empty frame on error
                    empty_frame = {
                        "frame": np.zeros(1920, dtype=np.int16),
                        "shape": (1, 1920),
                        "sample_rate": 48000,
                        "channels": 1,
                        "timestamp": time.time()
                    }
                    self.shared["mic_received"].put(empty_frame)
                    break
            else:
                # Send empty frame when disconnected
                empty_frame = {
                    "frame": np.zeros(1920, dtype=np.int16),
                    "shape": (1, 1920),
                    "sample_rate": 48000,
                    "channels": 1,
                    "timestamp": time.time()
                }
                self.shared["mic_received"].put(empty_frame)
                await asyncio.sleep(0.02)  # 20ms delay
0.