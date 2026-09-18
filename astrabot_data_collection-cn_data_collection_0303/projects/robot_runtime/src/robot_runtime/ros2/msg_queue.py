"""ROS Message Queue

Bounded thread-safe queue for buffering ROS messages between
ROS callbacks and Dora tick processing.
"""

import threading
from collections import deque
from typing import List, Tuple, Optional
from loguru import logger


class BoundedROSMessageQueue:
    """Thread-safe bounded queue for ROS message buffering"""

    def __init__(self, maxsize: int = 100):
        """Initialize bounded message queue

        Args:
            maxsize: Maximum queue capacity
        """
        self._queue = deque(maxlen=maxsize)
        self._lock = threading.Lock()
        self._maxsize = maxsize
        self._drop_count = 0

    def push(self, topic: str, message: str) -> bool:
        """Push ROS message to queue

        Args:
            topic: ROS topic name
            message: ROS message payload

        Returns:
            True if message was added successfully
        """

        with self._lock:
            was_full = len(self._queue) >= self._maxsize

            # Add message (deque auto-drops oldest if at maxlen)
            self._queue.append((topic, message))

            # Warn and count drops
            if was_full:
                self._drop_count += 1
                logger.warning(f"ROS message queue full, dropping oldest message")

        return True

    def pop(self, max_items: Optional[int] = None) -> List[Tuple[str, str]]:
        """Pop messages from queue

        Args:
            max_items: Maximum number of messages to pop. If None, pop all.

        Returns:
            List of (topic, message) tuples
        """
        with self._lock:
            batch = []
            items_to_pop = (
                len(self._queue)
                if max_items is None
                else min(max_items, len(self._queue))
            )

            for _ in range(items_to_pop):
                batch.append(self._queue.popleft())
            return batch

    def size(self) -> int:
        """Get current queue size"""
        with self._lock:
            return len(self._queue)

    def clear(self):
        """Clear all messages from queue"""
        with self._lock:
            self._queue.clear()
            self._drop_count = 0
            logger.debug("ROS message queue cleared")

    def get_stats(self) -> dict:
        """Get queue statistics for monitoring"""
        with self._lock:
            return {
                "size": len(self._queue),
                "maxsize": self._maxsize,
                "usage_pct": len(self._queue) / self._maxsize * 100,
                "drop_count": self._drop_count,
            }
