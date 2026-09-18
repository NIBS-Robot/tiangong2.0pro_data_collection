import os
import asyncio
import logging
from pathlib import Path
import typer
from livekit import rtc, api
from livekit_ext_rpc import ExtRpcInvocationData
from livekit_ext_rpc import ExtRpcService, large_payload


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
)
logger = logging.getLogger(__name__)

current = Path(__file__).parent

app = typer.Typer()


async def create_token(api_key, api_secret, room_name):
    """Create access token for Alice"""
    token = api.AccessToken(api_key, api_secret)
    token = token.with_identity("alice").with_name("Alice")
    token = token.with_grants(
        api.VideoGrants(
            room_join=True,
            room=room_name,
            can_update_own_metadata=True,
        )
    )
    return token.to_jwt()


async def handle_greet(data: ExtRpcInvocationData):
    logger.info(
        f"Received greeting from {data.caller_identity}: {data.payload} "
        f"request id {data.request_id}, timeout {data.timeout_ms}"
    )
    greeting = f"Hello, {data.caller_identity}!".encode("utf-8")
    return greeting


async def handle_long(data: ExtRpcInvocationData):
    for i in range(5):
        await asyncio.sleep(1)
        logger.info(f"LONG RPC processing... {i + 1}/5")
    return b"long RPC done!"


@large_payload
async def handle_large(data: ExtRpcInvocationData):
    await asyncio.sleep(1)
    logger.info(f"Handled large payload size: {len(data.payload)}")
    with open(current / "img_resp.png", "wb") as f:
        f.write(data.payload)
    return b"large RPC done!"


@app.command()
def run(
    url: str = typer.Option(
        "ws://192.168.20.103:7880", help="LiveKit server websocket URL"
    ),
    api_key: str = typer.Option(
        os.getenv("LIVEKIT_API_KEY"),
        help="LiveKit API key (or set LIVEKIT_API_KEY env var)",
    ),
    api_secret: str = typer.Option(
        os.getenv("LIVEKIT_API_SECRET"),
        help="LiveKit API secret (or set LIVEKIT_API_SECRET env var)",
    ),
    room_name: str = typer.Option("rpc-test-room", help="LiveKit room name"),
):
    """Run Alice LiveKit RPC Server"""
    if not api_key or not api_secret:
        typer.echo(
            "API key and secret must be provided via CLI or environment variables."
        )
        raise typer.Exit(1)

    asyncio.run(main(url, api_key, api_secret, room_name))


async def main(url, api_key, api_secret, room_name):
    logger.info("Starting Alice LiveKit RPC Server")
    logger.info(f"URL: {url}")
    logger.info(f"Room: {room_name}")

    # Create room and service
    room_alice = rtc.Room()
    rpc_alice = ExtRpcService()

    # MUST call setup before connect
    rpc_alice.setup_room(room_alice)

    # Register methods
    rpc_alice.register_method("greet", handle_greet)
    rpc_alice.register_method("long", handle_long)
    rpc_alice.register_method("large", handle_large)

    # Create token
    token_alice = await create_token(
        api_key=api_key, api_secret=api_secret, room_name=room_name
    )

    # Connect to room
    await room_alice.connect(url, token_alice)
    logger.info("Alice connected to room")

    # Check available methods
    await rpc_alice.set_local_methods()
    logger.info("Local methods set: greet, long, large")

    # Keep the server running
    logger.info("Alice RPC server is running. Press Ctrl+C to stop.")

    try:
        # Wait indefinitely (or until interrupted)
        await asyncio.Event().wait()
    except KeyboardInterrupt:
        logger.info("Shutting down Alice RPC server...")
    finally:
        # Cleanup
        logger.info("Room disconnecting")
        await room_alice.disconnect()


if __name__ == "__main__":
    app()
