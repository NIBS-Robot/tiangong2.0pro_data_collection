#!/usr/bin/env python3
"""
Minimal LiveKit agent that subscribes to robot status updates.
"""

import random
import asyncio
import logging
from typing import Optional
from livekit import rtc, api

from livekit_ext_rpc import ExtRpcService
from livekit_ext_rpc import ExtRpcInvocationData

from retriever.integrations.dora_astra.examples.simple_daemon import (
    AddTwoInts,
    AddTwoIntsResponse,
    NavigateToPose,
)  # noqa: E402

logging.getLogger("livekit_ext_rpc.core").setLevel(logging.WARNING)


class SimpleAgent:
    """A minimal LiveKit agent that monitors robot status."""

    def __init__(self, room_url: str, token: str):
        """Initialize the agent with connection details."""
        self.room_url = room_url
        self.token = token
        self.room: Optional[rtc.Room] = None
        self.rpc_service = ExtRpcService()
        self.logger = logging.getLogger("SimpleAgent")
        self.has_remote_participant = False

    async def connect(self):
        """Connect to the LiveKit room."""
        self.room = rtc.Room()
        self.rpc_service.setup_room(self.room)
        self.rpc_service.register_method(AddTwoInts.__name__, self.handle_add)

        await self.room.connect(self.room_url, self.token)
        self.logger.info(f"Connected to room: {self.room.name}")

        # Check if there are already remote participants
        if len(self.room.remote_participants) > 0:
            self.has_remote_participant = True
            self.logger.info(
                f"Found {len(self.room.remote_participants)} remote participant(s)"
            )

        @self.room.on("participant_connected")
        def on_participant_connected(participant: rtc.RemoteParticipant):
            """Handle remote participant connection."""
            self.has_remote_participant = True
            self.logger.info(f"Remote participant connected: {participant.identity}")

        @self.room.on("participant_disconnected")
        def on_participant_disconnected(participant: rtc.RemoteParticipant):
            """Handle remote participant disconnection."""
            if len(self.room.remote_participants) == 0:
                self.has_remote_participant = False
                self.logger.info(
                    f"No remote participants left after {participant.identity} disconnected"
                )

        @self.room.on("data_received")
        def on_data_received(data: rtc.DataPacket):
            """Handle incoming data packets from robot."""
            self.logger.info(
                "received %s from %s: %s",
                data.topic,
                data.participant.identity,
                data.data.decode("utf-8"),
            )

    async def handle_add(self, data: ExtRpcInvocationData):
        """Handle AddTwoInts RPC request from robot daemon."""
        req = AddTwoInts.model_validate_json(data.payload.decode("utf-8"))
        result = req.a + req.b
        self.logger.info(f"AddTwoInts: {req.a} + {req.b} = {result}")
        return AddTwoIntsResponse(result=result).model_dump_json().encode("utf-8")

    async def send_navigation_request(self):
        """Send Navigation RPC request to robot daemon."""
        try:
            nav_pose = NavigateToPose(
                x=random.uniform(-2, 2),
                y=random.uniform(-5, 5),
            )
            self.logger.info(
                "Send navi request to robot-daemon: x=%.2f, y=%.2f",
                nav_pose.x,
                nav_pose.y,
            )
            resp = await self.rpc_service.perform_rpc(
                identity="robot-daemon",
                method=NavigateToPose.__name__,
                payload=nav_pose.model_dump_json().encode("utf-8"),
            )
            self.logger.info(
                "Get navi response from robot-daemon: %s", resp.decode("utf-8")
            )
        except Exception as e:
            self.logger.error(f"Failed to send navigation request: {e}")

    async def run(self):
        """Run the agent until interrupted."""
        try:
            while True:
                if self.has_remote_participant:
                    await self.send_navigation_request()
                else:
                    self.logger.debug("Waiting for remote participant to connect...")
                await asyncio.sleep(2.0)  # 0.5 Hz
        except KeyboardInterrupt:
            self.logger.info("Agent interrupted by user")
        finally:
            if self.room:
                await self.room.disconnect()
                self.logger.info("Disconnected from room")


async def main():
    """Main entry point for the agent."""

    room_url = "ws://192.168.10.18:7880"
    api_key = "devkey"
    api_secret = "secret"
    room_name = "test-robotd-room"
    identity = "agent"
    token = (
        api.AccessToken(api_key, api_secret)
        .with_identity(identity)
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room_name,
                can_update_own_metadata=True,
            )
        )
        .to_jwt()
    )

    # Create and run the agent
    agent = SimpleAgent(room_url, token)
    await agent.connect()
    await agent.run()


if __name__ == "__main__":
    asyncio.run(main())
