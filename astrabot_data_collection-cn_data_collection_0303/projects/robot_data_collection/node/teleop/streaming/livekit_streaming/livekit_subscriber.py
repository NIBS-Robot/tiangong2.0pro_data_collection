import asyncio
import logging
from signal import SIGINT, SIGTERM
from typing import Union
import cv2
import numpy as np
import threading
import time
import wave
import os
from datetime import datetime

from livekit import rtc, api

# ensure LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET are set

# 全局变量用于统计
topic_counter = {}
lock = threading.Lock()

# def start_topic_monitor():
#     def monitor():
#         while True:
#             time.sleep(2)
#             with lock:
#                 for topic, count in topic_counter.items():
#                     print(f"Topic '{topic}' frequency: {count/2:.1f} Hz in last 2s")
#                     topic_counter[topic] = 0
#     t = threading.Thread(target=monitor, daemon=True)
#     t.start()


async def main(room: rtc.Room) -> None:
    @room.on("participant_connected")
    def on_participant_connected(participant: rtc.RemoteParticipant) -> None:
        logging.info(
            "participant connected: %s %s", participant.sid, participant.identity
        )

    @room.on("participant_disconnected")
    def on_participant_disconnected(participant: rtc.RemoteParticipant):
        logging.info(
            "participant disconnected: %s %s", participant.sid, participant.identity
        )

    @room.on("local_track_published")
    def on_local_track_published(
        publication: rtc.LocalTrackPublication,
        track: Union[rtc.LocalAudioTrack, rtc.LocalVideoTrack],
    ):
        logging.info("local track published: %s", publication.sid)

    @room.on("active_speakers_changed")
    def on_active_speakers_changed(speakers: list[rtc.Participant]):
        logging.info("active speakers changed: %s", speakers)

    @room.on("local_track_unpublished")
    def on_local_track_unpublished(publication: rtc.LocalTrackPublication):
        logging.info("local track unpublished: %s", publication.sid)

    @room.on("track_published")
    def on_track_published(
        publication: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant
    ):
        logging.info(
            "track published: %s from participant %s (%s)",
            publication.sid,
            participant.sid,
            participant.identity,
        )

    @room.on("track_unpublished")
    def on_track_unpublished(
        publication: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant
    ):
        logging.info("track unpublished: %s", publication.sid)

    @room.on("track_subscribed")
    def on_track_subscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ):
        logging.info("track subscribed: %s %s", publication.sid, publication.name)
        if track.kind == rtc.TrackKind.KIND_VIDEO:
            pass
            # if publication.name == "video_image_left":
            #     video_stream = rtc.VideoStream(track)
            #     asyncio.create_task(display_video_frames(video_stream))
            # if publication.name == "video_image_right":
            #     video_stream = rtc.VideoStream(track)
            #     asyncio.create_task(display_video_frames(video_stream))
            # video_stream = rtc.VideoStream(track)
            # asyncio.create_task(display_video_frames(video_stream))
        elif track.kind == rtc.TrackKind.KIND_AUDIO:
            print("Subscribed to an Audio Track")
            # _audio_stream = rtc.AudioStream(track)
            # asyncio.create_task(display_audio_frames(_audio_stream))
            # audio_stream is an async iterator that yields AudioFrame

    @room.on("track_unsubscribed")
    def on_track_unsubscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ):
        logging.info("track unsubscribed: %s", publication.sid)

    @room.on("track_muted")
    def on_track_muted(
        publication: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant
    ):
        logging.info("track muted: %s", publication.sid)

    @room.on("track_unmuted")
    def on_track_unmuted(
        publication: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant
    ):
        logging.info("track unmuted: %s", publication.sid)

    @room.on("data_received")
    def on_data_received(data: rtc.DataPacket):
        # topic = getattr(data, "topic", "unknown")
        # print(topic)
        # if topic == "teleop-ack":
        print(f"Received ack from {data.participant.identity}: {data.data} from topic: {data.topic},  kind: {data.kind}")
        # with lock:
        #     topic_counter[topic] = topic_counter.get(topic, 0) + 1
        # logging.info("received data from %s: %s", data.participant.identity, data.data)

    @room.on("connection_quality_changed")
    def on_connection_quality_changed(
        participant: rtc.Participant, quality: rtc.ConnectionQuality
    ):
        logging.info("connection quality changed for %s", participant.identity)

    @room.on("track_subscription_failed")
    def on_track_subscription_failed(
        participant: rtc.RemoteParticipant, track_sid: str, error: str
    ):
        logging.info("track subscription failed: %s %s", participant.identity, error)

    @room.on("connection_state_changed")
    def on_connection_state_changed(state: rtc.ConnectionState):
        logging.info("connection state changed: %s", state)

    @room.on("connected")
    def on_connected() -> None:
        logging.info("connected")

    @room.on("disconnected")
    def on_disconnected() -> None:
        logging.info("disconnected")

    @room.on("reconnecting")
    def on_reconnecting() -> None:
        logging.info("reconnecting")

    @room.on("reconnected")
    def on_reconnected() -> None:
        logging.info("reconnected")

    token = (
        api.AccessToken()
        .with_identity("python-bot")
        .with_name("Python Bot")
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room="my-room",
            )
        )
        .to_jwt()
    )
    # token = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJuYW1lIjoiaG91c2Uyc3ViIiwidmlkZW8iOnsicm9vbUpvaW4iOnRydWUsInJvb20iOiJteS1yb29tIiwiY2FuUHVibGlzaCI6dHJ1ZSwiY2FuU3Vic2NyaWJlIjp0cnVlLCJjYW5QdWJsaXNoRGF0YSI6dHJ1ZX0sInN1YiI6ImhvdXNlMl9zdWIiLCJpc3MiOiJkZXZrZXkiLCJuYmYiOjE3NDc5NDA5NTcsImV4cCI6MTc0ODAyNzM1N30.nqSgcvhmU5Wmo3ECWH2CFWq4Do8VsuU8qMnXugnuj1A"
    await room.connect("ws://192.168.10.13:7880", token)
    logging.info("connected to room %s", room.name)
    logging.info("participants: %s", room.remote_participants)

    await asyncio.sleep(2)
    # await room.local_participant.publish_data("hello world")


async def display_audio_frames(audio_stream: rtc.AudioStream):
    frame_count = 0
    start_time = time.time()
    segment_duration = 5.0  # Duration of each audio segment in seconds
    current_segment = 0

    # Create recordings directory if it doesn't exist
    recordings_dir = "recordings"
    os.makedirs(recordings_dir, exist_ok=True)

    # Initialize WAV file
    wav_file = None
    first_frame = True

    # Statistics for diagnosis
    total_frames = 0
    silent_frames = 0
    max_peak = 0
    min_peak = float("inf")

    async for frame in audio_stream:
        try:
            # Get audio samples and convert to numpy array
            audio_samples = np.frombuffer(frame.frame.data, dtype=np.int16).reshape(
                -1, frame.frame.num_channels
            )

            # Calculate time elapsed
            current_time = time.time()
            elapsed = current_time - start_time

            # Update statistics
            total_frames += 1
            frame_peak = np.max(np.abs(audio_samples))
            max_peak = max(max_peak, frame_peak)
            min_peak = min(min_peak, frame_peak)

            # Check if frame is silent (all zeros or very low values)
            is_silent = frame_peak < 100  # Threshold for silence
            if is_silent:
                silent_frames += 1

            # Check if we need to start a new segment
            if int(elapsed / segment_duration) > current_segment:
                # Print segment statistics
                print(f"\nSegment {current_segment} Statistics:")
                print(f"  Total Frames: {total_frames}")
                print(
                    f"  Silent Frames: {silent_frames} ({silent_frames / total_frames * 100:.1f}%)"
                )
                print(f"  Max Peak: {max_peak}")
                print(f"  Min Peak: {min_peak}")
                print(f"  Sample Rate: {frame.frame.sample_rate} Hz")
                print(f"  Channels: {frame.frame.num_channels}")
                print(f"  Samples per channel: {frame.frame.samples_per_channel}")

                # Reset statistics for new segment
                total_frames = 0
                silent_frames = 0
                max_peak = 0
                min_peak = float("inf")

                # Close previous file if it exists
                if wav_file is not None:
                    wav_file.close()
                    print(f"\nFinished recording segment {current_segment}")

                # Start new segment
                current_segment = int(elapsed / segment_duration)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                wav_filename = os.path.join(
                    recordings_dir, f"audio_segment_{current_segment}_{timestamp}.wav"
                )

                # Initialize new WAV file
                wav_file = wave.open(wav_filename, "wb")
                wav_file.setnchannels(frame.frame.num_channels)
                wav_file.setsampwidth(2)  # 2 bytes for int16
                wav_file.setframerate(frame.frame.sample_rate)
                print(
                    f"\nStarted recording segment {current_segment} to {wav_filename}"
                )

            # Initialize WAV file with parameters from first frame if needed
            if first_frame and wav_file is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                wav_filename = os.path.join(
                    recordings_dir, f"audio_segment_{current_segment}_{timestamp}.wav"
                )
                wav_file = wave.open(wav_filename, "wb")
                wav_file.setnchannels(frame.frame.num_channels)
                wav_file.setsampwidth(2)  # 2 bytes for int16
                wav_file.setframerate(frame.frame.sample_rate)
                first_frame = False
                print(
                    f"\nStarted recording segment {current_segment} to {wav_filename}"
                )

            # Calculate basic audio statistics
            rms = np.sqrt(np.mean(np.square(audio_samples.astype(np.float32))))
            peak = np.max(np.abs(audio_samples))

            # Calculate frame rate
            frame_count += 1
            fps = frame_count / elapsed if elapsed > 0 else 0

            # Print audio frame information
            print(f"\nAudio Frame #{frame_count}:")
            print(f"  Time: {elapsed:.2f}s")
            print(f"  Segment: {current_segment}")
            print(f"  FPS: {fps:.1f}")
            print(f"  Sample Rate: {frame.frame.sample_rate} Hz")
            print(f"  Channels: {frame.frame.num_channels}")
            print(f"  Samples per channel: {frame.frame.samples_per_channel}")
            print(f"  RMS Level: {rms:.1f}")
            print(f"  Peak Level: {peak}")
            print(f"  Data shape: {audio_samples.shape}")
            print(f"  Is Silent: {is_silent}")

            # Write to WAV file
            if wav_file is not None:
                wav_file.writeframes(audio_samples.tobytes())

        except Exception as e:
            logging.error(f"Error processing audio frame: {e}")
            continue

    # Make sure to close the WAV file if it's still open
    if wav_file is not None:
        wav_file.close()
        print(f"\nFinished recording segment {current_segment}")

    # Print final statistics
    print("\nFinal Statistics:")
    print(f"  Total Frames: {total_frames}")
    print(
        f"  Silent Frames: {silent_frames} ({silent_frames / total_frames * 100:.1f}%)"
    )
    print(f"  Max Peak: {max_peak}")
    print(f"  Min Peak: {min_peak}")


async def display_video_frames(video_stream: rtc.VideoStream):
    async for frame in video_stream:
        try:
            # Get the frame data from the VideoFrameEvent
            frame_data = frame.frame.data
            frame_data = np.frombuffer(frame_data, dtype=np.uint8)

            # Calculate dimensions
            width = frame.frame.width
            height = frame.frame.height

            # For I420 format (YUV420)
            # Y plane: width * height
            # U plane: width/2 * height/2
            # V plane: width/2 * height/2
            y_size = width * height
            uv_size = (width // 2) * (height // 2)

            # Split the data into Y, U, and V planes
            y = frame_data[:y_size].reshape(height, width)
            u = frame_data[y_size : y_size + uv_size].reshape(height // 2, width // 2)
            v = frame_data[y_size + uv_size :].reshape(height // 2, width // 2)

            # Upsample U and V planes to match Y plane size
            u = cv2.resize(u, (width, height), interpolation=cv2.INTER_LINEAR)
            v = cv2.resize(v, (width, height), interpolation=cv2.INTER_LINEAR)

            # Merge YUV planes
            yuv = cv2.merge([y, u, v])

            # Convert YUV to BGR
            frame_bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
            print(width, height, frame_bgr.sum())

            # Display the frame
            cv2.imshow("LiveKit Video", frame_bgr)

            # Break the loop if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        except Exception as e:
            logging.error(f"Error processing video frame: {e}")
            continue

    cv2.destroyAllWindows()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        handlers=[logging.FileHandler("basic_room.log"), logging.StreamHandler()],
    )

    loop = asyncio.get_event_loop()
    room = rtc.Room(loop=loop)

    async def cleanup():
        await room.disconnect()
        loop.stop()

    asyncio.ensure_future(main(room))
    for signal in [SIGINT, SIGTERM]:
        loop.add_signal_handler(signal, lambda: asyncio.ensure_future(cleanup()))

    try:
        loop.run_forever()
    finally:
        loop.close()
