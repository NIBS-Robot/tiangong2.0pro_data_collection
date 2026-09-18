'''
Author: jinhong.yu yjh849625800@gmail.com
Date: 2025-05-20 12:43:23
LastEditors: jinhong.yu yjh849625800@gmail.com
LastEditTime: 2025-06-15 22:57:32
FilePath: /code/projects/robot_learning/robot_learning/data_collection_dora/node/teleop/streaming/livekit_streaming/livekit_data_publisher.py
Description: 

'''
import logging
import asyncio
from signal import SIGINT, SIGTERM
from livekit import rtc, api
import time

# Set the following environment variables with your own values
TOKEN = (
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
URL = "ws://localhost:7880"


async def main(room: rtc.Room):
    await room.connect(URL, TOKEN)
    print("Connected to room:", room.name)

    # 200Hz = 每5ms一次
    while True:
        await room.local_participant.publish_data(
            "hello from publisher{}".format(time.time()),
            reliable=True,
            topic="teleop_ack"
        )
        # print("Published data")
        await asyncio.sleep(1)  # 5ms

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            logging.FileHandler("data_stream_example.log"),
            logging.StreamHandler(),
        ],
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