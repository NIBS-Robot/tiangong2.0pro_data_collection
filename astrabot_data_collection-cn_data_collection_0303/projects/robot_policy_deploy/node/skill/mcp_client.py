"""
@TODO (C.C): move to a different place
"""

import os
import argparse
import asyncio
from fastmcp import Client


async def async_input(prompt: str) -> str:
    """Async wrapper for input() to prevent blocking the event loop"""
    return await asyncio.to_thread(input, prompt)


async def main():
    """
    An interactive client to connect to the VLAMCPServer and call its tools.
    """
    # Set up argument parser to allow overriding host and port
    parser = argparse.ArgumentParser(description="Client for VLAMCP Server")
    parser.add_argument(
        "--host",
        type=str,
        default=os.getenv("HOST", "127.0.0.1"),
        help="Host of the MCP server",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", 5000)),
        help="Port of the MCP server",
    )
    args = parser.parse_args()

    # Construct the full URL with the MCP endpoint path (with trailing slash)
    server_url = f"http://{args.host}:{args.port}/mcp/"
    print(f"Attempting to connect to: {server_url}")

    try:
        # Connect to the FastMCP server using the correct Client class
        client = Client(server_url)
        async with client:
            print(f"Successfully connected to MCP server at {server_url}")

            # Test the connection with a ping
            try:
                await client.ping()
                print("Server ping successful!")
            except Exception as ping_error:
                print(f"Server ping failed: {ping_error}")
                # Continue anyway, some servers might not support ping

            # List available tools
            try:
                tools = await client.list_tools()
                print("Available tools:", [tool.name for tool in tools])
            except Exception as tools_error:
                print(f"Failed to list tools: {tools_error}")
                return

            # Interactive loop to call tools
            while True:
                print("\n----------------------------------------")
                command = (
                    (await async_input("Enter command (pick, place, stop, or quit): "))
                    .strip()
                    .lower()
                )

                if command == "quit":
                    print("Exiting client.")
                    break

                elif command == "stop":
                    try:
                        print("Calling 'stop'...")
                        result = await client.call_tool("stop", {})
                        print(f"Server response: {result}")
                    except Exception as e:
                        print(f"An error occurred calling 'stop': {e}")

                elif command in ["pick", "place"]:
                    try:
                        x_input = await async_input(
                            f"Enter x-coordinate for {command}: "
                        )
                        y_input = await async_input(
                            f"Enter y-coordinate for {command}: "
                        )

                        x = float(x_input)
                        y = float(y_input)

                        print(f"Calling '{command}' with x={x}, y={y}...")
                        result = await client.call_tool(command, {"x": x, "y": y})
                        print(f"Server response: {result}")

                    except ValueError:
                        print(
                            "Invalid input. Please enter numeric values for coordinates."
                        )
                    except Exception as e:
                        print(f"An error occurred calling '{command}': {e}")

                else:
                    print(
                        "Invalid command. Please choose from 'pick', 'place', 'stop', or 'quit'."
                    )

    except Exception as e:
        print(f"Error: Could not connect to the MCP server at {server_url}")
        print(f"Error details: {e}")
        print("Please ensure the server is running and accessible.")

        # Try to provide helpful debugging information
        print("\nDebugging information:")
        print(f"- Server URL: {server_url}")
        print(f"- Host: {args.host}")
        print(f"- Port: {args.port}")
        print("- Make sure the MCP server is running with HTTP transport")
        print("- Check if the server is accessible at the specified host and port")
        return


if __name__ == "__main__":
    asyncio.run(main())
