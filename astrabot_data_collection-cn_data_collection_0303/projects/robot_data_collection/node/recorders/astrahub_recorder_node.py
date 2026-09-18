"""
AstraHub recorder node for robot data collection.

Author: Auto-generated
Date: 2025-01-XX
Description: Records robot episodes using AstraHub SDK's async logging API.
Connects directly from datasources without needing a data buffer node.
"""

import os
import time
import dora
import pyarrow as pa
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional

from astra_hub import AstraHubClient, ManagedAstraDataset
from astra_hub.dataset import AstraDataset
from astra_hub.exceptions import (
    AuthenticationError,
    ValidationError,
    ConnectionError as AstraConnectionError,
)

from robot_data_collection.node.recorders.astrahub_config_parser import (
    parse_config_to_builder,
)
from robot_common.data_types import DatasetEpisodeQuality
from robot_common.utils.dora import DoraImageCodec
from robot_common.robot_setups import RobotSetupConfig

from loguru import logger


class AstraHubRecorder:
    """Recorder for AstraHub dataset using async logging API."""

    def __init__(self):
        """Initialize recorder with environment variables."""
        # AstraHub configuration
        self.base_url = os.getenv("ASTRAHUB_BASE_URL")
        self.api_key = os.getenv("ASTRAHUB_API_KEY")
        self.org_slug = os.getenv("ASTRAHUB_ORG_SLUG")
        self.dataset_slug = os.getenv("ASTRAHUB_DATASET_SLUG")

        if not self.base_url or not self.api_key:
            raise ValueError(
                "[astrahub_recorder] ASTRAHUB_BASE_URL and ASTRAHUB_API_KEY must be set"
            )
        if not self.org_slug:
            raise ValueError("[astrahub_recorder] ASTRAHUB_ORG_SLUG must be set")

        # Robot configuration
        robot_type = os.getenv("ROBOT_TYPE")
        if not robot_type:
            raise ValueError("[astrahub_recorder] ROBOT_TYPE must be set")

        # Initialize task setup config from the robot type used.
        self.task_setup_config = RobotSetupConfig.get_task_config(robot_type)
        logger.info(f"[dataset_recorder] Using task setup from {robot_type}.")

        sensor_preprocessor: dict = (
            self.task_setup_config.data_transform.sensor_preprocessor
        )  # To preprocess the sensor data.
        self.sensor_preprocessor = lambda key, val: sensor_preprocessor({key: val})[key]

        self.task_id = os.getenv("TASK_ID", "")
        self.collector_name = os.getenv("COLLECTOR_NAME", "N/A")
        self.skill_config_path = os.getenv("SKILL_CONFIG")
        self.send_instruction = bool(int(os.getenv("SEND_INSTRUCTION", 0)))

        if not self.skill_config_path:
            raise ValueError("[astrahub_recorder] SKILL_CONFIG must be set")

        # Initialize AstraHub client
        try:
            self.client = AstraHubClient(base_url=self.base_url, api_key=self.api_key)
            # Verify connection
            self.client.verify_connection()
            print(f"[astrahub_recorder] Connected to AstraHub at {self.base_url}")
        except (AuthenticationError, AstraConnectionError) as e:
            raise RuntimeError(f"[astrahub_recorder] Failed to connect to AstraHub: {e}")

        # Load or create dataset
        try:
            self.dataset: ManagedAstraDataset = parse_config_to_builder(
                client=self.client,
                config_path=self.skill_config_path,
                org_slug=self.org_slug,
                dataset_slug=self.dataset_slug,
            )
            print(f"[astrahub_recorder] Dataset ready: {self.dataset.path}")
        except Exception as e:
            raise RuntimeError(f"[astrahub_recorder] Failed to load/create dataset: {e}")

        # Episode state
        self.current_skill_id: Optional[str] = None
        self.current_skill_instruction: Optional[str] = None

        # Load skill config for validation
        import yaml

        with open(self.skill_config_path, "r", encoding="utf-8") as f:
            self.skill_config = yaml.safe_load(f)
        self.skill_ids = self.skill_config.get("skill_ids", [])

        if self.send_instruction:
            self.data_collection_instruction = "Ready to record"

    def _get_feature_name(self, input_id: str) -> str:
        """Get dataset feature name for a Dora input ID.

        The input_id must match a feature name in the dataset exactly.
        User is responsible for ensuring the graph connections use correct feature names.

        Args:
            input_id: Dora input identifier (must match dataset feature name)

        Returns:
            Feature name in dataset

        Raises:
            ValueError: If input_id does not exist in dataset features
        """
        if input_id not in self.dataset.features:
            available_features = sorted(self.dataset.features.keys())
            raise ValueError(
                f"[astrahub_recorder] Unknown feature: '{input_id}'. "
                f"Available features: {available_features}"
            )
        return input_id

    @property
    def is_recording(self) -> bool:
        """Get recording state."""
        return self.dataset.is_recording

    def toggle_recording(self) -> bool:
        """Toggle recording state and handle episode start/stop.

        Returns:
            True if recording started, False if stopped
        """
        if not self.dataset.is_recording:
            self.dataset.start_episode()
            return True
        try:
            self.dataset.stop_episode()
            return False
        except Exception as e:
            logger.exception(e)
            return False

    def handle_next_skill(self):
        """Handle next skill trigger by calling dataset.next_skill() and updating local state."""
        try:
            skill_id = self.dataset.next_skill()
            self.current_skill_id = skill_id
            
            # Look up skill instruction from dataset skills
            # Note: dataset.skills is dict[str, SkillMetadata], but next_skill() returns skill_id
            skill_metadata = self.dataset.skills.get(skill_id)
            if skill_metadata:
                # Handle both string and list instruction formats
                instruction = skill_metadata.instruction
                if isinstance(instruction, list):
                    self.current_skill_instruction = instruction[0] if instruction else "No instruction"
                else:
                    self.current_skill_instruction = instruction
            else:
                self.current_skill_instruction = f"Skill: {skill_id}"
                logger.warning(f"[astrahub_recorder] Skill metadata not found for {skill_id}")
            
            logger.info(f"[astrahub_recorder] Skill advanced to: {skill_id}")
            
            if self.send_instruction:
                self.data_collection_instruction = self.current_skill_instruction
                
        except Exception as e:
            logger.warning(f"[astrahub_recorder] Error handling next_skill: {e}")

    def log_feature(self, input_id: str, event: dict[str, Any]):
        """Log a feature value to the dataset.

        Args:
            input_id: Dora input identifier
            value: Feature value (numpy array, image, etc.)
            metadata: Optional metadata dict (required for video/image features)
            timestamp: Optional timestamp (if None, uses current time relative to episode start)
        """
        try:
            # Get feature name (validates that input_id exists in dataset)
            feature_name = self._get_feature_name(input_id)
            value = event["value"]
            metadata = event.get("metadata")
            feature_info = self.dataset.features[feature_name]

            # Handle video/image features using DoraImageCodec
            if feature_info.dtype in ("video", "image"):
                if metadata is None:
                    print(f"[astrahub_recorder] Warning: No metadata provided for video/image feature {input_id}")
                    return
                
                try:
                    pil_image = DoraImageCodec.decode(event)
                    value = np.asarray(pil_image, dtype=np.uint8)
                except Exception as e:
                    print(f"[astrahub_recorder] Error decoding image for {input_id}: {e}")
                    return
            else:
                # TODO: so weird...
                value = value.to_numpy().flatten()

            # Log to dataset
            # apply transform before logging
            # TODO: more accurate timestamp
            self.dataset.log(feature_name, self.sensor_preprocessor(feature_name, value))

        except Exception as e:
            logger.exception(e)

    def save_episode(self, quality: str):
        """Save the current episode with quality label.

        Args:
            quality: Episode quality ("smooth", "corrected", "fail", "abort")
        """
        if quality not in DatasetEpisodeQuality._value2member_map_:
            print(f"[astrahub_recorder] Invalid quality: {quality}")
            if self.send_instruction:
                self.data_collection_instruction = f"Invalid quality: {quality}"
            return

        if self.dataset.is_recording:
            print("[astrahub_recorder] Cannot save while recording. Stop episode first.")
            if self.send_instruction:
                self.data_collection_instruction = "Cannot save while recording. Stop episode first."
            return

        if quality == DatasetEpisodeQuality.ABORT:
            print("[astrahub_recorder] Episode aborted")
            # Clear episode state without saving
            try:
                # Try to stop episode if it's still active
                if hasattr(self.dataset, "_is_recording") and self.dataset._is_recording:
                    self.dataset.reset_episode()
            except Exception:
                pass
            finally:
                pass
            if self.send_instruction:
                self.data_collection_instruction = "Episode aborted"
            return

        # Prepare tasks list
        tasks = [self.task_id] if self.task_id else []
        if not tasks:
            print("[astrahub_recorder] Warning: No task_id set, using empty tasks list")

        try:
            # Save episode
            result = self.dataset.save_episode(
                tasks=tasks,
                quality=quality,
                collector_name=self.collector_name,
                collection_time=datetime.now(),
            )
            print(f"[astrahub_recorder] Episode saved. Quality: {quality}")
            if self.send_instruction:
                self.data_collection_instruction = f"Episode saved as {quality}"

        except Exception as e:
            logger.exception(e)

    def cleanup(self):
        """Clean up resources."""
        if hasattr(self, "client"):
            self.client.close()
        logger.info("[astrahub_recorder] Cleanup complete")


def main():
    """Main entry point for Dora node."""
    recorder = None
    try:
        recorder: AstraHubRecorder = AstraHubRecorder()
        node = dora.Node()
        print(f"[astrahub_recorder] Node initialized. Spinning...")

        # Main event loop
        for event in node:
            try:
                if event["type"] == "INPUT":
                    dora_id = event["id"]

                    # Handle feature data inputs (input_id must match feature name exactly)
                    if recorder.is_recording and dora_id in recorder.dataset.features:
                        recorder.log_feature(dora_id, event)

                    # Toggle recording
                    elif dora_id == "record_toggle":
                        try:
                            print(f"[astrahub_recorder] Record toggle event: {event['value'].to_numpy(zero_copy_only=False)}")
                            pressed = event["value"].to_numpy(zero_copy_only=False)[0]
                            if pressed:
                                episode_start = recorder.toggle_recording()
                                node.send_output("episode_status", pa.array([episode_start]))
                        except Exception as e:
                            print(f"[astrahub_recorder] Error handling record_toggle: {e}")

                    # Handle next skill trigger
                    elif dora_id == "next_skill":
                        try:
                            pressed = event["value"][0].as_py() if len(event["value"]) > 0 else False
                            if pressed:
                                recorder.handle_next_skill()
                        except Exception as e:
                            print(f"[astrahub_recorder] Error handling next_skill: {e}")

                    # Handle episode status (quality labels)
                    elif dora_id.startswith("status_"):
                        quality = dora_id.split("_")[-1]
                        print(f"[astrahub_recorder] Episode status: {quality}")
                        recorder.save_episode(quality)

                    # Handle termination
                    elif dora_id == "terminate":
                        recorder.cleanup()
                        break

                    # Send instruction if enabled
                    if recorder.send_instruction:
                        try:
                            node.send_output(
                                "data_collection_instruction",
                                pa.array([recorder.data_collection_instruction]),
                            )
                        except Exception as e:
                            print(f"[astrahub_recorder] Error sending instruction: {e}")

            except KeyboardInterrupt:
                raise
            except Exception as e:
                print(f"[astrahub_recorder] Error processing event: {e}")
                import traceback
                traceback.print_exc()
                # Continue processing events even if one fails

    except KeyboardInterrupt:
        print("[astrahub_recorder] Interrupted by user")
    except (AuthenticationError, AstraConnectionError) as e:
        print(f"[astrahub_recorder] Connection error: {e}")
        print("[astrahub_recorder] Please check ASTRAHUB_BASE_URL and ASTRAHUB_API_KEY")
        raise
    except ValidationError as e:
        print(f"[astrahub_recorder] Configuration validation error: {e}")
        raise
    except Exception as e:
        print(f"[astrahub_recorder] Fatal error: {e}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        if recorder is not None:
            try:
                recorder.cleanup()
            except Exception as e:
                print(f"[astrahub_recorder] Error during cleanup: {e}")


if __name__ == "__main__":
    main()

