#!/usr/bin/env python3
"""
Interactive CLI for calling robot skills via LiveKit RPC

This tool provides a beautiful TUI interface to connect to a LiveKit room
and call robot skills interactively. It automatically discovers available
skills and provides forms for entering parameters.

Usage:
    python robot_rpc_skill_caller.py --api-key YOUR_KEY --api-secret YOUR_SECRET [options]

Arguments:
    --server-url     LiveKit server URL (default: ws://localhost:7880)
    --api-key        LiveKit API key (required)
    --api-secret     LiveKit API secret (required)
    --room-name      Name of the LiveKit room (default: robot-room)
    --identity       Identity for this caller (default: skill-caller)
"""

import argparse
import asyncio
import sys
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box
import aioconsole

from livekit import api
from typing import Type

# Import the new cloud intelligence client
from robot_runtime.client import CloudIntelligenceClient
from robot_planning.skill.rpc import _SkillBase


@dataclass
class CallResult:
    """Result of an RPC call"""

    success: bool
    response: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)
    skill_name: str = ""


class SkillCaller:
    """Interactive skill caller with TUI interface"""

    def __init__(
        self,
        server_url: str,
        api_key: str,
        api_secret: str,
        room_name: str,
        identity: str,
    ):
        self.console = Console()

        # Configuration from CLI arguments
        self.server_url = server_url
        self.api_key = api_key
        self.api_secret = api_secret
        self.room_name = room_name
        self.identity = identity

        if not self.api_key or not self.api_secret:
            self.console.print("❌ [red]API key and API secret are required[/red]")
            sys.exit(1)

        # Cloud Intelligence Client
        self.client: Optional[CloudIntelligenceClient] = None
        self.skill_classes: Dict[Type[_SkillBase], str] = {}
        self.available_skills: Dict[Type[_SkillBase], str] = {}
        self.call_history: list[CallResult] = []

    def _get_skill_display_name(self, skill_class: Type[_SkillBase]) -> str:
        """Get a display name for a skill class"""
        return skill_class.__name__

    def _get_skill_classes_list(self) -> list[Type[_SkillBase]]:
        """Get list of all skill classes sorted by name"""
        return sorted(self.skill_classes.keys(), key=lambda cls: cls.__name__)

    async def _async_string_prompt(
        self, prompt_text: str, default: str | None = None
    ) -> str:
        """Async string prompt with rich formatting."""
        self.console.print(f"[cyan]{prompt_text}[/cyan]")
        if default:
            self.console.print(f"[dim](default: {default})[/dim]")

        try:
            result = await aioconsole.ainput(">>> ")
            return result.strip() if result.strip() else (default or "")
        except KeyboardInterrupt:
            raise

    async def _async_int_prompt(
        self, prompt_text: str, default: int | None = None
    ) -> int:
        """Async integer prompt with validation."""
        while True:
            try:
                self.console.print(f"[cyan]{prompt_text}[/cyan]")
                if default is not None:
                    self.console.print(f"[dim](default: {default})[/dim]")

                result = await aioconsole.ainput(">>> ")
                if result.strip() == "" and default is not None:
                    return default
                return int(result.strip())
            except ValueError:
                self.console.print("[red]Please enter a valid integer[/red]")
            except KeyboardInterrupt:
                raise

    async def _async_float_prompt(
        self, prompt_text: str, default: float | None = None
    ) -> float:
        """Async float prompt with validation."""
        while True:
            try:
                self.console.print(f"[cyan]{prompt_text}[/cyan]")
                if default is not None:
                    self.console.print(f"[dim](default: {default})[/dim]")

                result = await aioconsole.ainput(">>> ")
                if result.strip() == "" and default is not None:
                    return default
                return float(result.strip())
            except ValueError:
                self.console.print("[red]Please enter a valid number[/red]")
            except KeyboardInterrupt:
                raise

    async def _async_confirm_prompt(
        self, prompt_text: str, default: bool = True
    ) -> bool:
        """Async boolean confirmation prompt."""
        while True:
            try:
                self.console.print(f"[cyan]{prompt_text}[/cyan]")
                default_text = "Y/n" if default else "y/N"
                self.console.print(f"[dim]({default_text})[/dim]")

                result = await aioconsole.ainput(">>> ")
                result = result.strip().lower()

                if result == "":
                    return default
                elif result in ["y", "yes", "true", "1"]:
                    return True
                elif result in ["n", "no", "false", "0"]:
                    return False
                else:
                    self.console.print("[red]Please enter y/yes or n/no[/red]")
            except KeyboardInterrupt:
                raise

    async def _async_choice_prompt(
        self, prompt_text: str, choices: list[str], default: str | None = None
    ) -> str:
        """Async choice prompt with validation."""
        while True:
            try:
                self.console.print(f"[cyan]{prompt_text}[/cyan]")
                if default:
                    self.console.print(f"[dim](default: {default})[/dim]")
                self.console.print(f"[dim]Choices: {', '.join(choices)}[/dim]")

                result = await aioconsole.ainput(">>> ")
                result = result.strip()

                if result == "" and default:
                    return default
                elif result in choices:
                    return result
                else:
                    self.console.print(
                        f"[red]Please choose from: {', '.join(choices)}[/red]"
                    )
            except KeyboardInterrupt:
                raise

    async def _async_int_choice_prompt(
        self, prompt_text: str, choices: list[str]
    ) -> int:
        """Async integer choice prompt with validation."""
        while True:
            try:
                self.console.print(f"[cyan]{prompt_text}[/cyan]")
                self.console.print(f"[dim]Choices: {', '.join(choices)}[/dim]")

                result = await aioconsole.ainput(">>> ")
                result = result.strip()

                if result in choices:
                    return int(result)
                else:
                    self.console.print(
                        f"[red]Please choose from: {', '.join(choices)}[/red]"
                    )
            except ValueError:
                self.console.print("[red]Please enter a valid number[/red]")
            except KeyboardInterrupt:
                raise

    async def _create_room_token(self) -> str:
        """Create a LiveKit room token."""
        token = (
            api.AccessToken(self.api_key, self.api_secret)
            .with_identity(self.identity)
            .with_name(self.identity)
            .with_grants(
                api.VideoGrants(
                    room_join=True,
                    room=self.room_name,
                )
            )
        )
        return token.to_jwt()

    async def connect_to_room(self) -> bool:
        """Connect to the LiveKit room using the cloud intelligence client."""
        try:
            with self.console.status(
                "[bold green]Connecting to LiveKit room...", spinner="dots"
            ):
                # Create room token
                token = await self._create_room_token()

                # Create and connect client
                self.client = CloudIntelligenceClient(
                    server_url=self.server_url, token=token
                )
                await self.client.connect()

                # Get discovered skills (all registered skills)
                self.skill_classes = self.client.get_available_skills()

                # Get skills available in the room
                self.available_skills = self.client.get_available_skills_in_room()

            room_count = len(self.available_skills)
            total_count = len(self.skill_classes)
            self.console.print(
                f"✅ [green]Connected to LiveKit room: {self.room_name}[/green]"
            )
            self.console.print(
                f"   [dim]Found {room_count} available skills (out of {total_count} registered)[/dim]"
            )
            return True

        except Exception as e:
            self.console.print(f"❌ [red]Failed to connect to LiveKit room: {e}[/red]")
            return False

    def _display_welcome(self):
        """Display welcome screen with connection info."""
        welcome_text = f"""[bold cyan]🤖 Robot Skill Caller[/bold cyan]

[dim]Server:[/dim] {self.server_url}
[dim]Room:[/dim] {self.room_name}
[dim]Identity:[/dim] {self.identity}

[green]Available skills in room ({len(self.available_skills)}):[/green]
"""
        for skill_class in self._get_skill_classes_list():
            skill_name = self._get_skill_display_name(skill_class)
            is_available = skill_class in self.available_skills
            if is_available:
                welcome_text += (
                    f"  ✅ [green]{skill_name}[/green] - {skill_class.skill_type}\n"
                )
            else:
                welcome_text += f"  ⚪ [dim]{skill_name}[/dim] - {skill_class.skill_type} [dim](not in room)[/dim]\n"

        panel = Panel(
            welcome_text.strip(),
            title="🚀 Welcome",
            border_style="cyan",
            box=box.ROUNDED,
        )
        self.console.print(panel)

    def _display_skill_details(self, skill_class: Type[_SkillBase]):
        """Display detailed information about a skill."""
        if not self.client:
            return

        try:
            skill_info = self.client.get_skill_info(skill_class)
            skill_name = self._get_skill_display_name(skill_class)
            doc = skill_info["description"]
            is_available = self.client.is_skill_available(skill_class)
            availability_status = (
                "✅ Available in room" if is_available else "❌ Not available in room"
            )

            # Get request parameters
            request_fields = []
            for param in skill_info["parameters"]:
                req_text = (
                    "[red]*[/red]" if param["required"] else "[dim](optional)[/dim]"
                )
                request_fields.append(
                    f"  • [bold]{param['name']}[/bold] ({param['type']}) {req_text}"
                )
                request_fields.append(f"    {param['description']}")

            details_text = f"[bold]{doc}[/bold]\n\n"
            details_text += f"[cyan]Skill Type:[/cyan] {skill_class.skill_type}\n"
            details_text += f"[cyan]Availability:[/cyan] {availability_status}\n\n"
            details_text += "[cyan]Parameters:[/cyan]\n"

            if request_fields:
                details_text += "\n".join(request_fields)
            else:
                details_text += "  No parameters required"

            panel = Panel(
                details_text.strip(),
                title=f"📋 {skill_name}",
                border_style="blue",
                box=box.ROUNDED,
            )
            self.console.print(panel)

        except Exception as e:
            self.console.print(f"[red]Failed to get skill details: {e}[/red]")

    async def _collect_skill_parameters(
        self, skill_class: Type[_SkillBase]
    ) -> Dict[str, Any]:
        """Collect parameters for a skill using interactive prompts."""
        if not self.client:
            return {}

        try:
            skill_info = self.client.get_skill_info(skill_class)
            params = {}

            for param in skill_info["parameters"]:
                field_name = param["name"]
                field_type_str = param["type"]
                description = param["description"]
                required = param["required"]
                default_value = param["default"]

                prompt_text = f"[cyan]{field_name}[/cyan]"
                if description:
                    prompt_text += f" - {description}"
                if default_value is not None:
                    prompt_text += f" [dim](default: {default_value})[/dim]"
                if not required:
                    prompt_text += " [dim](optional)[/dim]"

                try:
                    if "float" in field_type_str.lower():
                        if required:
                            value = await self._async_float_prompt(prompt_text)
                        else:
                            value = await self._async_float_prompt(
                                prompt_text, default_value
                            )
                    elif "int" in field_type_str.lower():
                        if required:
                            value = await self._async_int_prompt(prompt_text)
                        else:
                            value = await self._async_int_prompt(
                                prompt_text, default_value
                            )
                    elif "bool" in field_type_str.lower():
                        value = await self._async_confirm_prompt(
                            prompt_text,
                            default_value if default_value is not None else True,
                        )
                    else:
                        # String or other types
                        if required:
                            value = await self._async_string_prompt(prompt_text)
                        else:
                            value = await self._async_string_prompt(
                                prompt_text,
                                str(default_value) if default_value is not None else "",
                            )
                            if value == "":
                                continue

                    params[field_name] = value

                except KeyboardInterrupt:
                    self.console.print(
                        "\n[yellow]Parameter collection cancelled[/yellow]"
                    )
                    return {}

            return params

        except Exception as e:
            self.console.print(f"[red]Failed to collect parameters: {e}[/red]")
            return {}

    async def _call_skill(
        self, skill_class: Type[_SkillBase], parameters: Dict[str, Any]
    ) -> CallResult:
        """Call a skill via the cloud intelligence client."""
        skill_name = self._get_skill_display_name(skill_class)

        if not self.client:
            return CallResult(
                success=False, error="Not connected to client", skill_name=skill_name
            )

        try:
            with self.console.status(
                f"[bold yellow]Calling {skill_name}...", spinner="dots"
            ):
                # Always use Request object for type safety since all skills inherit from _SkillBase
                if parameters:
                    request = skill_class.Request(**parameters)
                else:
                    # Create empty request - all skills have a Request class
                    request = skill_class.Request()
                result = await self.client.call_skill(request)

                return CallResult(
                    success=result.success,
                    response=result.response,
                    error=result.error,
                    skill_name=skill_name,
                )

        except Exception as e:
            return CallResult(success=False, error=str(e), skill_name=skill_name)

    def _display_call_result(
        self, skill_name: str, result: CallResult, parameters: Dict[str, Any]
    ):
        """Display the result of an RPC call."""
        if result.success:
            # Success result
            result_text = f"[green]✅ Successfully called {skill_name}[/green]\n\n"

            if parameters:
                result_text += "[cyan]Parameters:[/cyan]\n"
                for key, value in parameters.items():
                    result_text += f"  • {key}: {value}\n"
                result_text += "\n"

            if result.response:
                result_text += "[cyan]Response:[/cyan]\n"
                result_text += f"{result.response}\n"

            panel = Panel(
                result_text.strip(),
                title="🎉 Success",
                border_style="green",
                box=box.ROUNDED,
            )
        else:
            # Error result
            result_text = f"[red]❌ Failed to call {skill_name}[/red]\n\n"
            result_text += f"[red]Error:[/red] {result.error}"

            panel = Panel(
                result_text.strip(),
                title="💥 Error",
                border_style="red",
                box=box.ROUNDED,
            )

        self.console.print(panel)

    def _display_history(self):
        """Display call history."""
        if not self.call_history:
            self.console.print("[dim]No calls made yet[/dim]")
            return

        table = Table(title="📜 Call History", box=box.ROUNDED)
        table.add_column("Time", style="dim")
        table.add_column("Skill", style="cyan")
        table.add_column("Status", justify="center")
        table.add_column("Response", style="dim", max_width=40)

        for call in self.call_history[-10:]:  # Show last 10 calls
            status = "✅" if call.success else "❌"
            time_str = call.timestamp.strftime("%H:%M:%S")

            response_text = ""
            if call.success and call.response:
                response_text = (
                    str(call.response)[:37] + "..."
                    if len(str(call.response)) > 40
                    else str(call.response)
                )
            elif not call.success and call.error:
                response_text = (
                    call.error[:37] + "..." if len(call.error) > 40 else call.error
                )

            table.add_row(time_str, call.skill_name, status, response_text)

        self.console.print(table)

    async def interactive_loop(self):
        """Main interactive loop."""
        while True:
            self.console.print()

            # Main menu
            menu_text = """[bold cyan]What would you like to do?[/bold cyan]

[1] 🎯 Call a skill
[2] 📋 View skill details
[3] 📜 View call history
[4] 🔄 Reconnect to room
[5] 🚪 Exit
"""
            self.console.print(
                Panel(menu_text.strip(), border_style="cyan", box=box.ROUNDED)
            )

            try:
                choice = await self._async_choice_prompt(
                    "Choose an option", choices=["1", "2", "3", "4", "5"]
                )

                if choice == "1":
                    await self._handle_call_skill()
                elif choice == "2":
                    await self._handle_view_skill_details()
                elif choice == "3":
                    self._display_history()
                elif choice == "4":
                    await self._handle_reconnect()
                elif choice == "5":
                    break

            except KeyboardInterrupt:
                self.console.print("\n[yellow]Goodbye! 👋[/yellow]")
                break

    async def _handle_call_skill(self):
        """Handle skill calling workflow."""
        if not self.client:
            self.console.print(
                "[red]❌ Not connected to client. Please reconnect first.[/red]"
            )
            return

        # Select skill from available skills only
        available_skill_classes = list(self.available_skills.keys())
        if not available_skill_classes:
            self.console.print("[red]❌ No skills available in room[/red]")
            return

        self.console.print("\n[cyan]Available skills in room:[/cyan]")
        for i, skill_class in enumerate(available_skill_classes, 1):
            skill_name = self._get_skill_display_name(skill_class)
            self.console.print(f"  [{i}] {skill_name} ({skill_class.skill_type})")

        try:
            skill_index = (
                await self._async_int_choice_prompt(
                    "Select skill number",
                    choices=[
                        str(i) for i in range(1, len(available_skill_classes) + 1)
                    ],
                )
                - 1
            )

            skill_class = available_skill_classes[skill_index]
            skill_name = self._get_skill_display_name(skill_class)

            # Show skill details
            self._display_skill_details(skill_class)

            # Collect parameters
            self.console.print("\n[cyan]Enter parameters:[/cyan]")
            parameters = await self._collect_skill_parameters(skill_class)

            if not parameters:
                # Check if skill actually has parameters
                try:
                    skill_info = self.client.get_skill_info(skill_class)
                    if skill_info["parameters"]:
                        # User cancelled parameter collection
                        return
                except Exception:
                    pass

            # Make the call
            result = await self._call_skill(skill_class, parameters)

            # Display result
            self._display_call_result(skill_name, result, parameters)

            # Add to history
            self.call_history.append(result)

        except KeyboardInterrupt:
            self.console.print("\n[yellow]Skill call cancelled[/yellow]")

    async def _handle_view_skill_details(self):
        """Handle viewing skill details."""
        all_skill_classes = self._get_skill_classes_list()
        if not all_skill_classes:
            self.console.print("[red]❌ No skills available[/red]")
            return

        self.console.print("\n[cyan]All registered skills:[/cyan]")
        for i, skill_class in enumerate(all_skill_classes, 1):
            skill_name = self._get_skill_display_name(skill_class)
            is_available = skill_class in self.available_skills
            status = "✅" if is_available else "❌"
            self.console.print(
                f"  [{i}] {status} {skill_name} ({skill_class.skill_type})"
            )

        try:
            skill_index = (
                await self._async_int_choice_prompt(
                    "Select skill number (view details)",
                    choices=[str(i) for i in range(1, len(all_skill_classes) + 1)],
                )
                - 1
            )

            skill_class = all_skill_classes[skill_index]
            self._display_skill_details(skill_class)

        except KeyboardInterrupt:
            self.console.print("\n[yellow]Cancelled[/yellow]")

    async def _handle_reconnect(self):
        """Handle reconnection to room."""
        if self.client:
            try:
                await self.client.disconnect()
            except Exception:
                pass
            self.client = None

        await self.connect_to_room()

    async def cleanup(self):
        """Clean up resources."""
        if self.client:
            try:
                await self.client.disconnect()
            except Exception:
                pass

    async def run(self):
        """Main entry point."""
        try:
            # Display welcome screen
            self._display_welcome()

            # Connect to room
            if not await self.connect_to_room():
                return

            # Start interactive loop
            await self.interactive_loop()

        finally:
            await self.cleanup()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Interactive CLI for calling robot skills via LiveKit RPC",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This tool provides a beautiful TUI interface to connect to a LiveKit room
and call robot skills interactively. It automatically discovers available
skills and provides forms for entering parameters.
""",
    )

    parser.add_argument(
        "--server-url",
        default="ws://localhost:7880",
        help="LiveKit server URL (default: ws://localhost:7880)",
    )
    parser.add_argument("--api-key", required=True, help="LiveKit API key")
    parser.add_argument("--api-secret", required=True, help="LiveKit API secret")
    parser.add_argument(
        "--room-name",
        default="robot-room",
        help="Name of the LiveKit room (default: robot-room)",
    )
    parser.add_argument(
        "--identity",
        default="skill-caller",
        help="Identity for this caller (default: skill-caller)",
    )

    return parser.parse_args()


async def main():
    """Main entry point."""
    args = parse_args()
    caller = SkillCaller(
        server_url=args.server_url,
        api_key=args.api_key,
        api_secret=args.api_secret,
        room_name=args.room_name,
        identity=args.identity,
    )
    await caller.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
