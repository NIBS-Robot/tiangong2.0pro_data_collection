import os
import asyncio
import logging
from pathlib import Path
import typer
from livekit import rtc, api
from livekit_ext_rpc import ExtRpcInvocationData
from livekit_ext_rpc import ExtRpcService, large_payload

# Setup logging to see what's happening
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
)
logger = logging.getLogger(__name__)

current = Path(__file__).parent

app = typer.Typer()


async def create_tokens(api_key, api_secret, room_name):
    """Create access tokens for participants"""
    # Token for participant A - UNIQUE identity
    token_a = api.AccessToken(api_key, api_secret)
    token_a = token_a.with_identity("alice").with_name("Alice")
    token_a = token_a.with_grants(
        api.VideoGrants(
            room_join=True,
            room=room_name,
            can_update_own_metadata=True,
        )
    )
    # Token for participant B - DIFFERENT unique identity
    token_b = api.AccessToken(api_key, api_secret)
    token_b = token_b.with_identity("bob").with_name("Bob")
    token_b = token_b.with_grants(
        api.VideoGrants(
            room_join=True,
            room=room_name,
            can_update_own_metadata=True,
        )
    )
    return token_a.to_jwt(), token_b.to_jwt()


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
    tasks: str = typer.Option(
        "greet,long,large,timeout",
        help="Comma-separated list of tasks to run: greet,long,large,timeout",
    ),
):
    """Run Alice/Bob LiveKit RPC Example"""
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


async def main(url, api_key, api_secret, room_name, selected_tasks=None):
    if selected_tasks is None:
        selected_tasks = ["greet", "long", "large", "timeout"]

    # room and service
    room_alice = rtc.Room()
    room_bob = rtc.Room()
    rpc_alice = ExtRpcService()
    rpc_bob = ExtRpcService()
    # Prefer call setup before connect
    rpc_alice.setup_room(room_alice)
    rpc_bob.setup_room(room_bob)
    # register method
    rpc_alice.register_method("greet", handle_greet)
    rpc_alice.register_method("long", handle_long)
    rpc_alice.register_method("large", handle_large)
    # create tokens
    token_alice, token_bob = await create_tokens(
        api_key=api_key, api_secret=api_secret, room_name=room_name
    )
    # connect to room
    await room_alice.connect(url, token_alice)
    await room_bob.connect(url, token_bob)
    # check available methods
    await rpc_alice.set_local_methods()
    # Give LiveKit a moment to propagate Alice's updated metadata
    # Without this brief delay Bob may not immediately see the methods
    await asyncio.sleep(1)
    logger.info(f"Method available: {rpc_bob.get_remote_methods()}")
    # Prepare tasks based on selection
    tasks = []
    task_names = []

    if "greet" in selected_tasks:
        greet_task = asyncio.create_task(
            rpc_bob.perform_rpc(identity="alice", method="greet", payload=b"intial")
        )
        tasks.append(greet_task)
        task_names.append("Greet RPC")

    if "long" in selected_tasks:
        long_task = asyncio.create_task(
            rpc_bob.perform_rpc(identity="alice", method="long", payload=b"")
        )
        tasks.append(long_task)
        task_names.append("Long RPC")

    if "large" in selected_tasks:
        # large binary payload
        with open(current / "img_req.png", "rb") as f:
            img = f.read()
        large_task = asyncio.create_task(
            rpc_bob.perform_rpc(identity="alice", method="large", payload=img)
        )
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

    # gather results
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
    await room_alice.disconnect()
    await room_bob.disconnect()


if __name__ == "__main__":
    app()
