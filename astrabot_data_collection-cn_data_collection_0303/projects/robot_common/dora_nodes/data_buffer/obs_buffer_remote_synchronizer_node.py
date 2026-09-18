"""
TODO: Deprecate this file. Update to use the new data ring buffer.
TODO: Left for reference.

Remote synchronizer node
Node Input:
- data_dict: dict
- video/streams

All the data will have timestamp_us as metadata.

Node Output:
- obs buffer

Create a node to synchronize the data from the video/streams and the data_dict.

Strategy:
- Create a buffer queue for each stream
- For each data in the buffer queue, find the corresponding data in the data_dict
- If the data is not found, skip it
- If the data is found, add it to the obs buffer
"""

import dora
import yaml
import pyarrow as pa
from collections import deque
from robot_common.utils.utils_fn import force_getenv
import logging
import numpy as np

logger = logging.getLogger("obs_buffer_remote_synchronizer_node")


class ObsStateSynchronizer:
    def __init__(self, dataset_config: str, tolerance_us: int = 10000):
        """
        Args:
            dataset_config: str
            tolerance_us: int tolerance for the timestamp in microseconds, default is 10000 (10ms)
        """
        with open(dataset_config, "r") as f:
            dataset_config = yaml.safe_load(f)

        self.image_deques: dict[str, deque[tuple[int, np.ndarray]]] = {}
        self.data_deque: deque[tuple[int, dict]] = deque()
        self.tolerance_us = tolerance_us

    def put_image(self, topic: str, image: np.ndarray, timestamp_us: str):
        """Put the image into the buffer

        Args:
            topic: str
            image: np.ndarray
            timestamp_us: str
        """
        timestamp_us: int = int(timestamp_us)
        # check for increasing timestamp
        if not self.image_deques.get(topic):
            self.image_deques[topic] = deque()

        if (
            len(self.image_deques[topic]) > 0
            and timestamp_us <= self.image_deques[topic][-1][0]
        ):
            logger.warning(
                f"Timestamp {timestamp_us} is not greater than the last timestamp {self.image_deques[topic][-1][0]} for topic {topic}"
            )
            # raise ValueError(
            #     f"Timestamp {timestamp_us} is not greater than the last timestamp {self.image_deques[topic][-1][0]} for topic {topic}"
            # )
        self.image_deques[topic].append((timestamp_us, image))

    def put_data(self, data_dict: dict, timestamp_us: str):
        """Put the data into the buffer
        Args:
            data_dict: dict
            timestamp_us: int
        """
        logger.debug(f"Received obs_buffer with keys: {list(data_dict.keys())}")
        # print(f"Received obs_buffer with timestamp: {timestamp_us}")
        timestamp_us: int = int(timestamp_us)
        # check for increasing timestamp
        if self.data_deque and timestamp_us <= self.data_deque[-1][0]:
            logger.warning(
                f"Timestamp {timestamp_us} is not greater than the last timestamp {self.data_deque[-1][0]}"
            )
            # raise ValueError(
            #     f"Timestamp {timestamp_us} is not greater than the last timestamp {self.data_deque[-1][0]}"
            # )
        self.data_deque.append((timestamp_us, data_dict))

    def pop_obs(self) -> dict | None:
        """Pop the observation from the buffer

        Returns:
            dict | None: the observation, or None if the data is not ready
        """
        if not self._check_ready():
            return None
        data_timestamp_us, data_dict = self.data_deque.popleft()
        for k in self.image_deques.keys():
            # NOTE: not popping the image from the deque
            # image_timestamp_us, image = self.image_deques[k][0]
            image_timestamp_us, image = self.image_deques[k][-1]
            # TODO: fails if our assumption is wrong
            if abs(image_timestamp_us - data_timestamp_us) > self.tolerance_us:
                logger.debug(
                    f"Image timestamp {image_timestamp_us} is not within tolerance {self.tolerance_us} of data timestamp {data_timestamp_us}"
                )
                # raise ValueError(
                #     f"Image timestamp {image_timestamp_us} is not within tolerance {self.tolerance_us} of data timestamp {data_timestamp_us}"
                # )
            data_dict[k] = image
        return data_dict

    def _check_ready(self) -> bool:
        """Check if the data is ready to be popped

        NOTE: under the assumption that the data is always faster than the video stream,
              we only need to check if the video stream is ready.

        Returns:
            bool: True if the data is ready to be popped, False otherwise
        """
        if not self.data_deque:
            logger.debug("No data to pop")
            return False
        data_ts = self.data_deque[0][0]
        for k in self.image_deques.keys():
            # make sure we get the "latest" image
            while (
                len(self.image_deques[k]) > 1
                and self.image_deques[k][1][0] < data_ts + self.tolerance_us
            ):
                self.image_deques[k].popleft()
            print("Image deque size: ", len(self.image_deques[k]))

            if self.image_deques[k][0][0] < data_ts - self.tolerance_us:
                logger.warning(
                    f"Image timestamp {self.image_deques[k][0][0]} is not within tolerance {self.tolerance_us} of data timestamp {data_ts}"
                )
                return True
                # return False

        return True


def handle_input(
    event: dict, obs_state_synchronizer: ObsStateSynchronizer, node: dora.Node
) -> bool:
    """Handle the input event

    Args:
        event: dict
        obs_state_synchronizer: ObsStateSynchronizer
        node: dora.Node

    Returns:
        bool: True if should continue, False if should stop
    """
    match event["id"]:
        case "obs_buffer":
            obs_state_synchronizer.put_data(
                event["value"].to_numpy(zero_copy_only=False).item(),
                event["metadata"]["timestamp_us"],
            )
        case "stop":
            return False
        case "tick":
            obs = obs_state_synchronizer.pop_obs()
            if obs:
                logger.debug(f"Sending obs with keys: {list(obs.keys())}")
                logger.debug(
                    f"Sending obs with types: {[type(v) for v in obs.values()]}"
                )
                node.send_output(
                    output_id="obs_buffer",
                    data=pa.array([obs]),
                )
            else:
                logger.debug("No obs to send")
        case _:
            if not event["metadata"].get("timestamp_us"):
                logger.debug(f"No timestamp_us found for event: {event}, skipping")
                return True

            obs_state_synchronizer.put_image(
                event["id"],
                event["value"].to_numpy(),
                event["metadata"]["timestamp_us"],
            )
    return True


def main():
    obs_state_synchronizer = ObsStateSynchronizer(force_getenv("DATASET_CONFIG"))
    node = dora.Node()
    for event in node:
        if event["type"] == "INPUT":
            if not handle_input(event, obs_state_synchronizer, node):
                break
        elif event["type"] == "STOP":
            break

    logger.info("Stopping the node")


if __name__ == "__main__":
    main()
