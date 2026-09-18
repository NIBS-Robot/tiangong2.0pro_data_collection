import asyncio
import logging
from signal import SIGINT, SIGTERM
from livekit import api, rtc
import cv2


WIDTH, HEIGHT = 1280, 720
FPS = 30

# ensure LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET are set


async def main(room: rtc.Room):
    token = (
        api.AccessToken()
        .with_identity("python-publisher")
        .with_name("Python Publisher")
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room="my-room",
            )
        )
        .to_jwt()
    )

    @room.on("participant_disconnected")
    def on_participant_disconnected(participant: rtc.Participant):
        logging.info(
            f"participant {participant.identity} disconnected, reason: {rtc.DisconnectReason.Name(participant.disconnect_reason)}"
        )

    url = "ws://localhost:7880"
    logging.info("connecting to %s", url)
    try:
        await room.connect(url, token)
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

    asyncio.ensure_future(publish_camera(source))

    # uncomment the below to test Track Subscription Permissions
    # https://docs.livekit.io/home/client/tracks/publish/#subscription-permissions
    # await asyncio.sleep(10)

    # logging.info(
    #     "setting track subscription permissions to False, no one can subscribe to the track"
    # )
    # room.local_participant.set_track_subscription_permissions(allow_all_participants=False)

    # await asyncio.sleep(10)

    # logging.info("allowing user to subscribe to the track")
    # room.local_participant.set_track_subscription_permissions(
    #     allow_all_participants=False,
    #     participant_permissions=[
    #         rtc.ParticipantTrackPermission(
    #             participant_identity="allowed-user-identity",
    #             allow_all=True,
    #         )
    #     ],
    # )


async def publish_camera(source: rtc.VideoSource, camera_id=0):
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


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        handlers=[logging.FileHandler("publish_hue.log"), logging.StreamHandler()],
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