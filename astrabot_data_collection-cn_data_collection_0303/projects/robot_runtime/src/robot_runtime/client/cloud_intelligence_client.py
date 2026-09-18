"""Cloud Intelligence Client for calling robot skills via LiveKit RPC"""

import json
from typing import Dict, Any, Optional, Type, Union, overload
from pydantic import BaseModel

from livekit_ext_rpc import ExtRpcService
from livekit import rtc

from .skill_proxy import SkillProxy, SkillCallResult
from .exceptions import ConnectionError, SkillNotFoundError

# Import skill definitions to understand available skills
from robot_planning.skill.rpc import _SkillBase, SkillMeta, SkillType, robot_skills


class CloudIntelligenceClient:
    """Client for calling robot skills via LiveKit RPC with automatic skill discovery and type safety

    This client provides a type-safe interface for calling robot skills over LiveKit RPC.
    It automatically discovers available skills and provides both legacy string-based
    and modern type-safe Request object APIs.

    Examples:
        Basic usage with async context manager:

        ```python
        from robot_runtime.client import CloudIntelligenceClient
        from robot_planning.skill.rpc.robot_skills import PickupChess
        from livekit import api

        # Create LiveKit token
        token = api.AccessToken("api_key", "api_secret")\\
            .with_identity("client")\\
            .with_grants(api.VideoGrants(room_join=True, room="robot-room"))\\
            .to_jwt()

        # Use client with async context manager
        async with CloudIntelligenceClient("ws://localhost:7880", token) as client:
            # Type-safe skill calling (recommended)
            request = PickupChess.Request(x=100.0, y=200.0)
            result = await client.call_skill(request)

            if result.success:
                print(f"Success: {result.response}")
            else:
                print(f"Error: {result.error}")
        ```

        Manual connection management:

        ```python
        client = CloudIntelligenceClient("ws://localhost:7880", token)
        try:
            await client.connect()

            # Check skill availability
            if client.is_skill_available(PickupChess):
                request = PickupChess.Request(x=100.0, y=200.0)
                result = await client.call_skill(request)

            # Legacy string-based API (still supported)
            result = await client.call_skill("pickup_chess", x=100.0, y=200.0)

        finally:
            await client.disconnect()
        ```

        Skill discovery and inspection:

        ```python
        async with CloudIntelligenceClient("ws://localhost:7880", token) as client:
            # Get all registered skills
            all_skills = client.get_available_skills()
            for skill_class, description in all_skills.items():
                print(f"{skill_class.__name__}: {description}")

            # Get only skills available in current room
            room_skills = client.get_available_skills_in_room("robot")

            # Get detailed skill information
            info = client.get_skill_info(PickupChess)
            print(f"Parameters: {info['parameters']}")

            # Check which participants provide skills
            participants = client.get_room_participants_with_skills()
        ```

        Error handling:

        ```python
        from robot_runtime.client import CloudIntelligenceError, SkillNotFoundError

        try:
            async with CloudIntelligenceClient("ws://localhost:7880", token) as client:
                result = await client.call_skill(PickupChess.Request(x=100, y=200))

        except SkillNotFoundError as e:
            print(f"Skill not found: {e}")
        except CloudIntelligenceError as e:
            print(f"Client error: {e}")
        ```

        Real-world skill calling examples:

        ```python
        async with CloudIntelligenceClient("ws://localhost:7880", token) as client:
            # Example 1: Robot chess piece manipulation
            from robot_planning.skill.rpc.robot_skills import PickupChess, PlaceChess, StopRollout

            # Pick up a chess piece at coordinates (150, 300)
            pickup_result = await client.call_skill(PickupChess.Request(x=150.0, y=300.0))
            if pickup_result.success:
                print("Successfully picked up chess piece")

                # Place the piece at new coordinates (400, 250)
                place_result = await client.call_skill(PlaceChess.Request(x=400.0, y=250.0))
                if place_result.success:
                    print("Successfully placed chess piece")
                else:
                    print(f"Failed to place: {place_result.error}")
            else:
                print(f"Failed to pickup: {pickup_result.error}")

            # Stop robot rollout (no parameters needed)
            stop_result = await client.call_skill(StopRollout.Request())
            print(f"Stop rollout result: {stop_result.success}")

            # Example 2: Agent skill for condition checking
            from cloud_intelligence.agents.agent_skills import CheckCondition

            # Check if a condition is met using VLM analysis
            condition_result = await client.call_skill(
                CheckCondition.Request(condition="Is the chess piece on the target square?")
            )
            if condition_result.success:
                response = condition_result.response
                print(f"Condition met: {response.condition}")
                print(f"Reason: {response.reason}")

            # Example 3: Batch skill execution with error handling
            skills_to_execute = [
                PickupChess.Request(x=100, y=100),
                PlaceChess.Request(x=200, y=200),
                StopRollout.Request()
            ]

            results = []
            for skill_request in skills_to_execute:
                try:
                    result = await client.call_skill(skill_request)
                    results.append(result)
                    if not result.success:
                        print(f"Skill failed: {result.error}")
                        break  # Stop on first failure
                except Exception as e:
                    print(f"Exception calling skill: {e}")
                    break

            print(f"Executed {len(results)} skills successfully")
        ```
    """

    def __init__(self, server_url: str, token: str):
        """Initialize the client

        Args:
            server_url: LiveKit server URL (e.g., "ws://localhost:7880")
            token: LiveKit room token for authentication
        """
        self.server_url = server_url
        self.token = token
        self.rpc_service = ExtRpcService()
        self.room: Optional[rtc.Room] = None
        self._skill_classes: Dict[str, Type[_SkillBase]] = {}
        self._skills: Optional[SkillProxy] = None

    @property
    def skills(self) -> SkillProxy:
        """Access to dynamically generated skill methods"""
        if self._skills is None:
            raise ConnectionError("Must call connect() before accessing skills")
        return self._skills

    @property
    def is_connected(self) -> bool:
        """Check if connected to LiveKit room"""
        return (
            self.room is not None
            and self.room.connection_state == rtc.ConnectionState.CONN_CONNECTED
        )

    async def connect(self) -> None:
        """Connect to LiveKit room and discover available skills

        This method establishes a connection to the LiveKit room using the provided
        server URL and token, then automatically discovers all available skills
        from registered skill classes and sets up the skill proxy for method calls.

        Raises:
            ConnectionError: If connection to LiveKit room fails

        Example:
            ```python
            client = CloudIntelligenceClient("ws://localhost:7880", token)
            await client.connect()

            # Now you can check what skills are available
            skills = client.get_available_skills()
            ```

        Note:
            Prefer using the async context manager instead of manual connect/disconnect:
            ```python
            async with CloudIntelligenceClient(url, token) as client:
                # Client is automatically connected and will be disconnected on exit
                pass
            ```
        """
        try:
            # Create room instance
            self.room = rtc.Room()
            self.rpc_service.setup_room(self.room)

            # Connect to room
            await self.room.connect(self.server_url, self.token)

            # Discover available skills
            await self._discover_skills()

            # Create skill proxy
            self._skills = SkillProxy(self, self._skill_classes)

        except Exception as e:
            raise ConnectionError(f"Failed to connect to LiveKit room: {e}") from e

    async def disconnect(self) -> None:
        """Disconnect from LiveKit room and clean up resources

        Safely disconnects from the LiveKit room and cleans up internal state.
        This method is safe to call multiple times and will not raise exceptions
        if already disconnected.

        Example:
            ```python
            client = CloudIntelligenceClient("ws://localhost:7880", token)
            await client.connect()

            # Do some work...

            await client.disconnect()  # Safe to call multiple times
            ```

        Note:
            When using the async context manager, disconnect is called automatically:
            ```python
            async with CloudIntelligenceClient(url, token) as client:
                # disconnect() is called automatically on exit
                pass
            ```
        """
        if self.room:
            try:
                await self.room.disconnect()
            except Exception:
                pass
            finally:
                self.room = None
                self._skills = None

    async def _discover_skills(self) -> None:
        """Discover available skills from the registry"""
        # Get all robot skills from the registry
        self._skill_classes = SkillMeta.get_skill_registry()

    async def _call_skill_rpc(
        self, skill_name: str, parameters: Dict[str, Any]
    ) -> SkillCallResult:
        """Internal method to make RPC calls"""
        if not self.room:
            return SkillCallResult(
                success=False, error="Not connected to room", skill_name=skill_name
            )

        try:
            # Find remote participant that has this method
            methods = self.rpc_service.get_remote_methods()
            destination = None

            for identity, method_list in methods.items():
                if skill_name in method_list:
                    destination = identity
                    break

            if not destination:
                return SkillCallResult(
                    success=False,
                    error=f"Method '{skill_name}' not found in any remote participant",
                    skill_name=skill_name,
                )

            # Convert parameters to JSON payload
            payload = json.dumps(parameters).encode("utf-8") if parameters else b""

            # Make RPC call
            response_str: str = await self.rpc_service.perform_rpc(
                method=skill_name,
                identity=destination,
                payload=payload,
            )

            # Parse response
            response_data: dict = json.loads(response_str)

            if "error" in response_data:
                return SkillCallResult(
                    success=False, error=response_data["error"], skill_name=skill_name
                )
            else:
                return SkillCallResult(
                    success=True, response=response_data, skill_name=skill_name
                )

        except Exception as e:
            return SkillCallResult(success=False, error=str(e), skill_name=skill_name)

    def _find_skill_class_by_request(
        self, request: BaseModel
    ) -> Optional[Type[_SkillBase]]:
        """Find the skill class that contains this Request type"""
        request_type = type(request)

        for skill_class in self._skill_classes.values():
            if hasattr(skill_class, "Request") and skill_class.Request == request_type:
                return skill_class
        return None

    @overload
    async def call_skill(self, request: BaseModel) -> SkillCallResult: ...

    @overload
    async def call_skill(self, skill_name: str, **parameters) -> SkillCallResult: ...

    async def call_skill(
        self, skill_name_or_request: Union[str, BaseModel], **parameters
    ) -> SkillCallResult:
        """Call a skill by name/parameters or by Request object

        Args:
            skill_name_or_request: Either:
                - Name of the skill to call (e.g., "pickup_chess" or "robot.PickupChess")
                - A skill Request instance (e.g., PickupChess.Request(x=100, y=200))
            **parameters: Skill parameters as keyword arguments (only used with string skill_name)

        Returns:
            SkillCallResult with success status and response data

        Examples:
            # Type-safe API using Request objects (recommended)
            from robot_planning.skill.rpc.robot_skills import PickupChess
            request = PickupChess.Request(x=100, y=200)
            result = await client.call_skill(request)

            # Legacy string-based API (still supported)
            result = await client.call_skill("pickup_chess", x=100, y=200)
        """
        if not self.is_connected:
            raise ConnectionError("Must be connected to call skills")

        # Handle Request object case
        if isinstance(skill_name_or_request, BaseModel):
            request = skill_name_or_request

            # Find the skill class that owns this Request type
            skill_class = self._find_skill_class_by_request(request)
            if not skill_class:
                raise SkillNotFoundError(
                    f"No skill found for request type {type(request).__name__}"
                )

            # Get the RPC name for this skill
            rpc_name = skill_class.skill_rpc_name

            # Call the RPC with the request data
            result = await self._call_skill_rpc(rpc_name, request.model_dump())

            # Parse response using skill's Response model
            if result.success and result.response and hasattr(skill_class, "Response"):
                try:
                    typed_response = skill_class.Response(**result.response)
                    result.response = typed_response
                except Exception:
                    # Keep original response if parsing fails
                    pass

            return result

        # Handle string skill name case (legacy API)
        skill_name = skill_name_or_request

        # Delegate to skill proxy for consistent behavior
        if "." not in skill_name:
            # Use method name (e.g., "pickup_chess")
            method = getattr(self.skills, skill_name)
            return await method(**parameters)
        else:
            # Convert RPC name to method name and delegate
            method_name = SkillProxy.rpc_name_to_method_name(skill_name)
            method = getattr(self.skills, method_name)
            return await method(**parameters)

    def get_available_skills(
        self, skill_type: SkillType | None = None
    ) -> dict[Type[_SkillBase], str]:
        """Get dictionary of available skill classes and their descriptions

        Returns all registered skill classes, regardless of whether they're
        currently available in the room. Use get_available_skills_in_room()
        to get only skills that are actually callable right now.

        Args:
            skill_type: Optional filter by skill type ("robot" or "agent")

        Returns:
            Dict mapping skill classes to descriptions

        Examples:
            ```python
            # Get all registered skills
            all_skills = client.get_available_skills()
            for skill_class, description in all_skills.items():
                print(f"{skill_class.__name__}: {description}")

            # Get only robot skills
            robot_skills = client.get_available_skills("robot")

            # Get only agent skills
            agent_skills = client.get_available_skills("agent")
            ```

        See Also:
            get_available_skills_in_room(): Get skills that are actually available in room
            is_skill_available(): Check if a specific skill is available
        """
        if self._skills is None:
            return {}

        skills = {}
        for skill_class in self._skill_classes.values():
            if skill_type and skill_class.skill_type != skill_type:
                continue
            description = skill_class.__doc__ or "No description available"
            skills[skill_class] = description.strip()

        return skills

    @overload
    def get_skill_info(self, skill_class: Type[_SkillBase]) -> dict[str, Any]: ...

    @overload
    def get_skill_info(self, skill_name: str) -> dict[str, Any]: ...

    def get_skill_info(
        self, skill_class_or_name: Union[Type[_SkillBase], str]
    ) -> dict[str, Any]:
        """Get detailed information about a skill

        Args:
            skill_class_or_name: Either a skill class or skill name string

        Returns:
            Dictionary with skill information including parameters and description
        """
        if not self._skills:
            raise ConnectionError("Must be connected to get skill info")

        # Handle skill class case
        if isinstance(skill_class_or_name, type) and issubclass(
            skill_class_or_name, _SkillBase
        ):
            skill_class = skill_class_or_name
            rpc_name = skill_class.skill_rpc_name
            skill_name = SkillProxy.rpc_name_to_method_name(rpc_name)
        else:
            # Handle string skill name case (legacy)
            skill_name = skill_class_or_name
            rpc_name = skill_name
            if "." not in skill_name:
                rpc_name = self._skills._method_name_to_rpc_name(skill_name)
                if not rpc_name:
                    raise SkillNotFoundError(f"Skill '{skill_name}' not found")

            if rpc_name not in self._skill_classes:
                raise SkillNotFoundError(f"Skill '{rpc_name}' not found in registry")

            skill_class = self._skill_classes[rpc_name]

        info = {
            "skill_class": skill_class,
            "name": skill_name,
            "rpc_name": rpc_name,
            "skill_type": skill_class.skill_type,
            "description": skill_class.__doc__ or "No description available",
            "parameters": [],
        }

        # Get parameter information from Request model
        if hasattr(skill_class, "Request") and skill_class.Request.model_fields:
            for field_name, field_info in skill_class.Request.model_fields.items():
                param_info = {
                    "name": field_name,
                    "type": str(field_info.annotation),
                    "description": field_info.description or "No description",
                    "required": field_info.is_required(),
                    "default": field_info.default
                    if field_info.default is not None
                    else None,
                }
                info["parameters"].append(param_info)

        return info

    @overload
    def is_skill_available(self, skill_class: Type[_SkillBase]) -> bool: ...

    @overload
    def is_skill_available(self, skill_name: str) -> bool: ...

    def is_skill_available(
        self, skill_class_or_name: Union[Type[_SkillBase], str]
    ) -> bool:
        """Check if a skill is available in the current room

        This method checks if a skill is currently available for calling by
        verifying that at least one remote participant in the room provides
        the skill's RPC method.

        Args:
            skill_class_or_name: Either a skill class or skill name string

        Returns:
            True if skill is available in the room, False otherwise

        Examples:
            ```python
            from robot_planning.skill.rpc.robot_skills import PickupChess

            # Check using skill class (recommended)
            if client.is_skill_available(PickupChess):
                result = await client.call_skill(PickupChess.Request(x=100, y=200))
            else:
                print("PickupChess skill not available in room")

            # Check using skill name (legacy)
            if client.is_skill_available("pickup_chess"):
                result = await client.call_skill("pickup_chess", x=100, y=200)

            # Conditional skill execution
            skills_to_try = [PickupChess, PlaceChess, StopRollout]
            for skill_class in skills_to_try:
                if client.is_skill_available(skill_class):
                    print(f"{skill_class.__name__} is available")
                else:
                    print(f"{skill_class.__name__} is not available")
            ```
        """
        if not self.room or not self.is_connected:
            return False

        try:
            # Convert to RPC name
            if isinstance(skill_class_or_name, type) and issubclass(
                skill_class_or_name, _SkillBase
            ):
                rpc_name = skill_class_or_name.skill_rpc_name
            else:
                skill_name = skill_class_or_name
                if "." not in skill_name:
                    if not self._skills:
                        return False
                    rpc_name = self._skills._method_name_to_rpc_name(skill_name)
                    if not rpc_name:
                        return False
                else:
                    rpc_name = skill_name

            # Check if any remote participant has this method
            methods = self.rpc_service.get_remote_methods()
            for method_list in methods.values():
                if rpc_name in method_list:
                    return True

            return False
        except Exception:
            return False

    def get_available_skills_in_room(
        self, skill_type: SkillType | None = None
    ) -> dict[Type[_SkillBase], str]:
        """Get skills that are actually available in the current room

        Unlike get_available_skills() which returns all registered skills,
        this method only returns skills that are currently callable because
        at least one remote participant in the room provides them.

        Args:
            skill_type: Optional filter by skill type ("robot" or "agent")

        Returns:
            Dict mapping skill classes to descriptions, filtered by room availability

        Examples:
            ```python
            # Get all skills available in room
            room_skills = client.get_available_skills_in_room()
            print(f"Can call {len(room_skills)} skills right now")

            # Get only robot skills available in room
            robot_skills = client.get_available_skills_in_room("robot")

            # Compare registered vs available skills
            all_skills = client.get_available_skills()
            room_skills = client.get_available_skills_in_room()
            print(f"Total registered: {len(all_skills)}")
            print(f"Available in room: {len(room_skills)}")

            # Only try to call skills that are available
            for skill_class, description in room_skills.items():
                print(f"✅ {skill_class.__name__}: {description}")
            ```

        See Also:
            get_available_skills(): Get all registered skills (may not be callable)
            is_skill_available(): Check if a specific skill is available
        """
        if not self.room or not self.is_connected:
            return {}

        available_skills = {}
        all_skills = self.get_available_skills(skill_type)

        for skill_class, description in all_skills.items():
            if self.is_skill_available(skill_class):
                available_skills[skill_class] = description

        return available_skills

    def get_room_participants_with_skills(self) -> dict[str, list[str]]:
        """Get mapping of participant identities to their available skills

        This method shows which participants in the room provide which skills,
        useful for understanding the distribution of skills across participants
        and for debugging skill availability issues.

        Returns:
            Dict mapping participant identity to list of skill RPC names

        Examples:
            ```python
            participants = client.get_room_participants_with_skills()

            # Show all participants and their skills
            for participant_id, skill_rpc_names in participants.items():
                print(f"Participant '{participant_id}' provides:")
                for rpc_name in skill_rpc_names:
                    print(f"  - {rpc_name}")

            # Check if specific skill is provided by anyone
            target_skill = "robot.PickupChess"
            providers = [pid for pid, skills in participants.items()
                        if target_skill in skills]
            if providers:
                print(f"{target_skill} is provided by: {providers}")
            else:
                print(f"{target_skill} is not available in room")

            # Get skill distribution statistics
            skill_counts = {}
            for skills in participants.values():
                for skill in skills:
                    skill_counts[skill] = skill_counts.get(skill, 0) + 1

            print("Skill availability:")
            for skill, count in skill_counts.items():
                print(f"  {skill}: {count} participant(s)")
            ```

        See Also:
            is_skill_available(): Check if a specific skill is available
            get_available_skills_in_room(): Get skills available for calling
        """
        if not self.room or not self.is_connected:
            return {}

        return self.rpc_service.get_remote_methods()

    async def __aenter__(self):
        """Async context manager entry"""
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):  # noqa: ARG002
        """Async context manager exit"""
        await self.disconnect()
