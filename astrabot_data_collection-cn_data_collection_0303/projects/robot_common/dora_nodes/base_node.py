'''
Author: Si-Yuan Huang siyuan.huang@astrabot.com
Date: 2025-08-08 10:01:23
LastEditors: Si-Yuan Huang siyuan.huang@astrabot.com
LastEditTime: 2025-08-08 14:50:36
FilePath: /rndcode/projects/robot_common/dora_nodes/base_node.py
Description: Base class for all Dora nodes with decorator-based input callback registration.
'''

import os
import dora
from functools import cached_property
from typing import Dict, Callable, Any, Union, List, Iterable


def register_callback(
    input_ids: Union[str, Iterable[str], Callable[[Any], Iterable[str]]]
):
    """
    Decorator to register a method as an input handler for one or more input IDs.

    Supports:
    - A single string ID
    - An iterable of string IDs (list/tuple/set)
    - A callable taking `self` and returning an iterable of IDs (resolved at instance init)
    """
    def decorator(func: Callable) -> Callable:
        # Store as `_dora_input_ids` for flexibility; keep backward compatibility in registry
        func._dora_input_ids = input_ids
        return func
    return decorator


class DoraNode:
    def __init__(self, name: str = "BaseDoraNode"):
        """_summary_

        Args:
            name (str, optional): _description_. Defaults to "BaseDoraNode".

        Methods:
            run: Main event loop that processes Dora events and dispatches to registered handlers.
            send_output: Convenience method to send output data.
            get_env: Retrieve an environment variable with optional casting and defaults.
            _cast_env_value: Cast an env string using a provided caster or smart auto-casting.
            _parse_bool: Parse a string to a boolean value.
        """
        self.node = dora.Node()
        self.name = name

        self._input_callbacks: Dict[str, Callable] = {}
        self._terminate_main_loop: bool = False
        self._register_all_callbacks()

    @property
    def dataflow_descriptor(self) -> List[Dict[str, Any]]:
        """
        Get the graph where the node is part of.
        """
        return self.node.dataflow_descriptor()["nodes"]

    @cached_property
    def global_envs(self) -> Dict[str, Any]:
        """
        Get the global envs of the node.
        HACK: This is a hack to get the global envs of the node.
        """
        global_envs = {}
        for node_descriptor_dict in self.dataflow_descriptor:
            if node_descriptor_dict["id"] == "global_envs":
                global_envs = node_descriptor_dict["env"]
                break
        return global_envs

    @property
    def input_ids(self) -> List[str]:
        """
        Get the input IDs of the node.
        """
        return list(self._input_callbacks.keys())

    def _register_all_callbacks(self):
        """
        Automatically discover and register all methods decorated with @register_fn
        """
        for attr_name in dir(self):
            attr = getattr(self, attr_name)  # Self-method.
            if callable(attr) and hasattr(attr, '_dora_input_ids'):
                # Prefer new multi-id attribute; fall back to legacy single-id
                ids_spec = getattr(attr, '_dora_input_ids', None)

                # Resolve callable spec with instance if needed
                if callable(ids_spec) and not isinstance(ids_spec, (str, bytes)):
                    resolved_ids = ids_spec(self)  # Sometimes need attributes in the instance to resolve.
                else:
                    resolved_ids = ids_spec

                # Normalize to iterable of strings
                if isinstance(resolved_ids, (str, bytes)):
                    input_ids: List[str] = [str(resolved_ids)]
                else:
                    input_ids = [str(x) for x in resolved_ids]

                for input_id in input_ids:
                    self._input_callbacks[input_id] = attr
                # print(f"[{self.name}] Registered handler '{attr_name}' for inputs {input_ids}")

    def register_input_callback(self, input_id: str, callback: Callable) -> None:
        """
        Set the input callback for a specific input ID.
        """
        self._input_callbacks[input_id] = callback

    def run(self):
        """
        Main event loop that processes Dora events and dispatches to registered handlers
        """
        for event in self.node:
            if event['type'] != 'INPUT':
                continue
            event_id = event['id']
            if event_id in self._input_callbacks:
                # try:
                callback_fn = self._input_callbacks[event_id]
                callback_fn(event)
                # except Exception as e:
                #     print(f"[{self.name}] Error handling event '{event_id}': {e}")
            else:
                raise NotImplementedError(f"No handler registered for input '{event_id}'")
            if self._terminate_main_loop:
                break
        self.cleanup()

    def send_output(
        self,
        output_id: str,
        data: Any,
        metadata: dict = None,
    ):
        """
        Convenience method to send output data
        """
        self.node.send_output(output_id, data, metadata=metadata)

    def get_env(
        self,
        key: str,
        cast: type = None,
        default: Any = None,
        required: bool = False,
    ) -> Any:
        """
        Retrieve an environment variable with optional casting and defaults.

        Args:
            key: Env var name.
            default: Fallback value if the env var is not set.
            cast: Type or callable to cast the string value (e.g., int, float, bool, str, or custom).
                  If not provided, type is inferred from `default` when available; otherwise auto-cast.
            required: If True and the env var is missing, raises a ValueError (unless `default` provided).

        Returns:
            The typed value.
        """
        if key in os.environ:
            raw_value = os.environ.get(key)
        elif key in self.global_envs:
            raw_value = self.global_envs.get(key)
            print(f"Got env '{key}' from global envs: {raw_value}")
        elif required:
            raise ValueError(f"Required env '{key}' is not set")
        else:
            raw_value = None

        if raw_value is None:
            value = default
        else:
            value = self._cast_env_value(
                raw_value,
                cast or (type(default) if default is not None else None)
            )
        return value

    def _cast_env_value(
        self,
        raw: str,
        caster: Union[int, float, str, bool, Callable],
    ) -> Any:
        """
        Cast an env string using a provided caster or smart auto-casting.
        """
        if caster is bool:
            return self._parse_bool(raw)
        if caster in (int, float, str):
            return caster(raw)
        if callable(caster):
            return caster(raw)
        # Auto-cast: bool -> int -> float -> str
        lowered = raw.strip().lower()
        if lowered in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
            return self._parse_bool(raw)
        try:
            return int(raw)
        except ValueError:
            pass
        try:
            return float(raw)
        except ValueError:
            pass
        return raw

    @staticmethod
    def _parse_bool(raw: str) -> bool:
        return str(raw).strip().lower() in {"1", "true", "yes", "on"}

    @register_callback("stop")
    def on_stop(self, event) -> None:
        print(f"Received stop signal, exiting main loop soon...")
        self.terminate_main_loop()

    def terminate_main_loop(self) -> None:
        """Cooperatively request the main loop to stop.

        Safe to call from any input callback. The loop will exit after the
        current event is processed, then `cleanup()` will be invoked.
        """
        self._terminate_main_loop = True

    def cleanup(self) -> None:
        # Define how should we cleanup the process
        pass

    # def parse_event_value(self, event: Dict[str, Any], cast: Any = None) -> Any:
    #     metadata = event.get("metadata", {})
        