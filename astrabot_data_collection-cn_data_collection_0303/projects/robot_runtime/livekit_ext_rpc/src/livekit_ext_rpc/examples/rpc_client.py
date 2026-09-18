import os
import asyncio
import logging
from pathlib import Path
import typer
from livekit import rtc, api
from livekit_ext_rpc import ExtRpcService
import time
import functools

# Setup logging to see what's happening
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
)
logger = logging.getLogger(__name__)

current = Path(__file__).parent

app = typer.Typer()


async def create_token(api_key, api_secret, room_name):
    """Create access token for Bob"""
    token = api.AccessToken(api_key, api_secret)
    token = token.with_identity("bob").with_name("Bob")
    token = token.with_grants(
        api.VideoGrants(
            room_join=True,
            room=room_name,
            can_update_own_metadata=True,
        )
    )
    return token.to_jwt()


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
    tasks: str = typer.Option(
        "greet,long,large,timeout",
        help="Comma-separated list of tasks to run: greet,long,large,timeout",
    ),
):
    """Run Bob LiveKit RPC Client"""
    if not api_key or not api_secret:
        typer.echo(
            "API key and secret must be provided via CLI or environment variables."
        )
        raise typer.Exit(1)

    # Parse tasks
    selected_tasks = [task.strip().lower() for task in tasks.split(",")]
    valid_tasks = {"greet", "long", "large", "timeout"}
    invalid_tasks = set(selected_tasks) - valid_tasks

    if invalid_tasks:
        typer.echo(
            f"Invalid tasks: {invalid_tasks}. Valid tasks are: {', '.join(valid_tasks)}"
        )
        raise typer.Exit(1)

    if not selected_tasks:
        typer.echo("At least one task must be specified.")
        raise typer.Exit(1)

    asyncio.run(main(url, api_key, api_secret, room_name, selected_tasks))


def async_timing(func):
    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        start_time = time.time()
        result = await func(*args, **kwargs)
        end_time = time.time()
        logger.info(
            f"{func.__name__} completed in {(end_time - start_time) * 1000:.2f}ms"
        )
        return result

    return wrapper


async def main(url, api_key, api_secret, room_name, selected_tasks):
    logger.info("Starting Bob LiveKit RPC Client")
    logger.info(f"URL: {url}")
    logger.info(f"Room: {room_name}")
    logger.info(f"Tasks: {selected_tasks}")

    # Create room and service
    room_bob = rtc.Room()
    rpc_bob = ExtRpcService()

    # Prefer call setup before connect
    rpc_bob.setup_room(room_bob)

    # Create token
    token_bob = await create_token(
        api_key=api_key, api_secret=api_secret, room_name=room_name
    )

    # Connect to room
    await room_bob.connect(url, token_bob)
    logger.info("Bob connected to room")

    # Check available methods
    await asyncio.sleep(1)  # Give time for Alice to register methods
    remote_methods = rpc_bob.get_remote_methods()
    logger.info(f"Methods available: {remote_methods}")

    # Prepare tasks based on selection
    tasks = []
    task_names = []

    if "greet" in selected_tasks:

        @async_timing
        async def greet_rpc():
            return await rpc_bob.perform_rpc(
                identity="alice", method="greet", payload=b"initial"
            )

        greet_task = asyncio.create_task(greet_rpc())
        tasks.append(greet_task)
        task_names.append("Greet RPC")

    if "long" in selected_tasks:

        @async_timing
        async def long_rpc():
            return await rpc_bob.perform_rpc(
                identity="alice", method="long", payload=b""
            )

        long_task = asyncio.create_task(long_rpc())
        tasks.append(long_task)
        task_names.append("Long RPC")

    if "large" in selected_tasks:
        # Large binary payload
        try:
            with open(current / "img_req.png", "rb") as f:
                img = f.read()
        except FileNotFoundError:
            logger.warning("img_req.png not found, creating dummy data")
            img = b"dummy image data" * 1000  # Create some dummy data

        @async_timing
        def large_rpc():
            return rpc_bob.perform_rpc(identity="alice", method="large", payload=img)

        large_task = asyncio.create_task(large_rpc())
        tasks.append(large_task)
        task_names.append("Large RPC")

    if "timeout" in selected_tasks:
        timeout_task = asyncio.create_task(
            rpc_bob.perform_rpc(
                identity="alice", method="long", payload=b"", timeout_ms=1000
            )
        )
        tasks.append(timeout_task)
        task_names.append("Timeout RPC")

    # Gather results
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Format results for better readability
    logger.info("=" * 50)
    logger.info("RPC RESULTS SUMMARY")
    logger.info("=" * 50)

    # Helper function to format result
    def format_result(name: str, result, max_length: int = 100):
        if isinstance(result, Exception):
            return f"❌ {name}: Exception - {type(result).__name__}: {str(result)}"
        else:
            # Convert bytes to string if possible
            if isinstance(result, bytes):
                try:
                    result_str = result.decode("utf-8")
                except UnicodeDecodeError:
                    result_str = f"<binary data: {len(result)} bytes>"
            else:
                result_str = str(result)

            # Truncate long results
            if len(result_str) > max_length:
                result_str = result_str[:max_length] + "..."

            return f"✅ {name}: {result_str}"

    # Log results for each task
    for name, result in zip(task_names, results):
        logger.info(format_result(name, result))

    logger.info("=" * 50)

    # Cleanup
    logger.info("Room disconnecting")
    await room_bob.disconnect()


if __name__ == "__main__":
    app()
