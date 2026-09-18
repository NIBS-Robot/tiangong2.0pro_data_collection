"""Unit tests for msg_queue.py"""

import pytest
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from robot_runtime.ros2.msg_queue import BoundedROSMessageQueue

pytestmark = pytest.mark.unit


class TestMessageQueueOperations:
    """Test core push/pop/clear operations"""

    def test_initialization_defaults(self):
        """Test queue initializes with sensible defaults"""
        queue = BoundedROSMessageQueue()

        assert queue._maxsize == 100
        assert queue.size() == 0
        assert queue._drop_count == 0
        assert isinstance(queue._lock, type(threading.Lock()))

    def test_initialization_custom_size(self):
        """Test queue accepts custom size"""
        queue = BoundedROSMessageQueue(maxsize=50)

        assert queue._maxsize == 50
        assert queue.size() == 0

    def test_single_message_push_pop(self):
        """Test basic push and pop operations"""
        queue = BoundedROSMessageQueue(maxsize=10)

        # Push message
        result = queue.push("/test_topic", "test_message")
        assert result is True
        assert queue.size() == 1

        # Pop message
        messages = queue.pop(max_items=1)
        assert len(messages) == 1
        assert messages[0] == ("/test_topic", "test_message")
        assert queue.size() == 0

    def test_multiple_message_push_pop(self):
        """Test handling multiple messages"""
        queue = BoundedROSMessageQueue(maxsize=10)

        # Push multiple messages
        test_data = [
            ("/topic_1", "message_1"),
            ("/topic_2", "message_2"),
            ("/topic_3", "message_3"),
        ]

        for topic, message in test_data:
            result = queue.push(topic, message)
            assert result is True

        assert queue.size() == 3

        # Pop subset
        messages = queue.pop(max_items=2)
        assert len(messages) == 2
        assert messages[0] == ("/topic_1", "message_1")
        assert messages[1] == ("/topic_2", "message_2")
        assert queue.size() == 1

        # Pop all remaining
        remaining = queue.pop()
        assert len(remaining) == 1
        assert remaining[0] == ("/topic_3", "message_3")
        assert queue.size() == 0

    def test_fifo_ordering(self):
        """Test messages are processed in FIFO order"""
        queue = BoundedROSMessageQueue(maxsize=10)

        # Push messages with clear ordering
        for i in range(5):
            queue.push(f"/topic_{i}", f"message_{i}")

        messages = queue.pop()
        assert len(messages) == 5

        # Verify FIFO order
        for i, (topic, message) in enumerate(messages):
            assert topic == f"/topic_{i}"
            assert message == f"message_{i}"

    def test_pop_empty_queue(self):
        """Test popping from empty queue"""
        queue = BoundedROSMessageQueue(maxsize=10)

        messages = queue.pop()
        assert messages == []

    def test_pop_more_than_available(self):
        """Test popping more items than available"""
        queue = BoundedROSMessageQueue(maxsize=10)
        queue.push("/test_topic", "test_message")

        messages = queue.pop(max_items=5)
        assert len(messages) == 1
        assert messages[0] == ("/test_topic", "test_message")

    def test_clear_operation(self):
        """Test queue clearing"""
        queue = BoundedROSMessageQueue(maxsize=10)

        # Add some messages and simulate drops
        for i in range(3):
            queue.push(f"/topic_{i}", f"message_{i}")
        queue._drop_count = 5  # Simulate some drops

        # Clear and verify
        queue.clear()
        assert queue.size() == 0
        assert queue._drop_count == 0


class TestMessageQueueStatistics:
    """Test stats reporting and monitoring"""

    def test_empty_queue_statistics(self):
        """Test statistics for empty queue"""
        queue = BoundedROSMessageQueue(maxsize=10)

        stats = queue.get_stats()
        assert stats["size"] == 0
        assert stats["maxsize"] == 10
        assert stats["usage_pct"] == 0.0
        assert stats["drop_count"] == 0

    def test_populated_queue_statistics(self):
        """Test statistics for queue with messages"""
        queue = BoundedROSMessageQueue(maxsize=10)

        # Add messages and simulate drops
        for i in range(3):
            queue.push(f"/topic_{i}", f"message_{i}")
        queue._drop_count = 2  # Simulate drops

        stats = queue.get_stats()
        assert stats["size"] == 3
        assert stats["maxsize"] == 10
        assert stats["usage_pct"] == 30.0
        assert stats["drop_count"] == 2

    def test_full_queue_statistics(self):
        """Test statistics for full queue"""
        queue = BoundedROSMessageQueue(maxsize=2)
        queue.push("/topic_1", "message_1")
        queue.push("/topic_2", "message_2")

        stats = queue.get_stats()
        assert stats["size"] == 2
        assert stats["usage_pct"] == 100.0


class TestMessageQueueOverflow:
    """Test bounded behavior and overflow handling"""

    def test_at_capacity_behavior(self):
        """Test queue behavior when at maximum capacity"""
        queue = BoundedROSMessageQueue(maxsize=3)

        # Fill to capacity
        for i in range(3):
            result = queue.push(f"/topic_{i}", f"message_{i}")
            assert result is True

        assert queue.size() == 3

    def test_overflow_drops_oldest_message(self):
        """Test overflow drops oldest message, keeps newest"""
        queue = BoundedROSMessageQueue(maxsize=2)

        # Fill queue
        queue.push("/topic_0", "message_0")
        queue.push("/topic_1", "message_1")

        # Add one more to trigger overflow
        result = queue.push("/topic_2", "message_2")

        # Verify overflow behavior
        assert result is True
        assert queue.size() == 2
        assert queue._drop_count == 1

        # Verify oldest message was dropped
        messages = queue.pop()
        assert len(messages) == 2
        assert messages[0] == ("/topic_1", "message_1")  # First was dropped
        assert messages[1] == ("/topic_2", "message_2")

    def test_multiple_overflows(self):
        """Test drop count accumulates correctly with multiple overflows"""
        queue = BoundedROSMessageQueue(maxsize=2)

        # Fill and overflow multiple times
        for i in range(5):
            queue.push(f"/topic_{i}", f"message_{i}")

        assert queue.size() == 2
        assert queue._drop_count == 3  # Dropped messages 0, 1, 2

        # Verify only latest messages remain
        messages = queue.pop()
        assert messages[0] == ("/topic_3", "message_3")
        assert messages[1] == ("/topic_4", "message_4")

    def test_single_capacity_overflow(self):
        """Test overflow behavior with maxsize=1"""
        queue = BoundedROSMessageQueue(maxsize=1)

        queue.push("/topic_0", "message_0")
        queue.push("/topic_1", "message_1")

        assert queue.size() == 1
        assert queue._drop_count == 1

        messages = queue.pop()
        assert len(messages) == 1
        assert messages[0] == ("/topic_1", "message_1")  # Only latest remains


class TestMessageQueueConcurrency:
    """Test thread safety and concurrent access"""

    def test_concurrent_push_operations(self):
        """Test multiple threads pushing simultaneously"""
        queue = BoundedROSMessageQueue(maxsize=100)
        num_threads = 10
        messages_per_thread = 10

        def push_messages(thread_id):
            for i in range(messages_per_thread):
                queue.push(f"/topic_{thread_id}_{i}", f"message_{thread_id}_{i}")

        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [executor.submit(push_messages, i) for i in range(num_threads)]
            for future in futures:
                future.result()

        assert queue.size() == num_threads * messages_per_thread

    def test_concurrent_pop_operations(self):
        """Test multiple threads popping simultaneously"""
        queue = BoundedROSMessageQueue(maxsize=100)

        # Pre-populate queue
        for i in range(50):
            queue.push(f"/topic_{i}", f"message_{i}")

        def pop_messages():
            return queue.pop(max_items=5)

        results = []
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(pop_messages) for _ in range(5)]
            for future in futures:
                results.extend(future.result())

        assert len(results) <= 50
        assert queue.size() == 50 - len(results)

    def test_concurrent_push_and_pop(self):
        """Test simultaneous producer and consumer operations"""
        queue = BoundedROSMessageQueue(maxsize=50)

        def producer():
            for i in range(25):
                queue.push(f"/producer_topic_{i}", f"producer_message_{i}")
                time.sleep(0.001)

        def consumer():
            messages = []
            for _ in range(10):
                batch = queue.pop(max_items=3)
                messages.extend(batch)
                time.sleep(0.001)
            return messages

        with ThreadPoolExecutor(max_workers=2) as executor:
            producer_future = executor.submit(producer)
            consumer_future = executor.submit(consumer)

            producer_future.result()
            consumed_messages = consumer_future.result()

        assert len(consumed_messages) > 0
        remaining_size = queue.size()
        assert remaining_size + len(consumed_messages) == 25

    def test_concurrent_statistics_access(self):
        """Test concurrent stats access during queue operations"""
        queue = BoundedROSMessageQueue(maxsize=20)

        def modify_queue():
            for i in range(10):
                queue.push(f"/topic_{i}", f"message_{i}")
                if i % 3 == 0:
                    queue.pop(max_items=1)

        def read_stats():
            stats_list = []
            for _ in range(20):
                stats_list.append(queue.get_stats())
                time.sleep(0.001)
            return stats_list

        with ThreadPoolExecutor(max_workers=3) as executor:
            modifier_futures = [executor.submit(modify_queue) for _ in range(2)]
            stats_future = executor.submit(read_stats)

            for future in modifier_futures:
                future.result()
            stats_list = stats_future.result()

        # Verify all stats calls returned valid data
        assert len(stats_list) == 20
        for stats in stats_list:
            assert "size" in stats
            assert "maxsize" in stats
            assert "usage_pct" in stats
            assert "drop_count" in stats
            assert 0 <= stats["size"] <= stats["maxsize"]
            assert 0 <= stats["usage_pct"] <= 100


class TestMessageQueueEdgeCases:
    """Test edge cases and boundary conditions"""

    def test_zero_max_items_pop(self):
        """Test pop with max_items=0"""
        queue = BoundedROSMessageQueue(maxsize=10)
        queue.push("/test_topic", "test_message")

        messages = queue.pop(max_items=0)
        assert messages == []
        assert queue.size() == 1  # Message should remain

    def test_very_large_max_items(self):
        """Test pop with very large max_items"""
        queue = BoundedROSMessageQueue(maxsize=10)
        queue.push("/test_topic", "test_message")

        messages = queue.pop(max_items=1000)
        assert len(messages) == 1
        assert queue.size() == 0

    def test_empty_topic_and_message(self):
        """Test handling of empty topic and message strings"""
        queue = BoundedROSMessageQueue(maxsize=10)

        result = queue.push("", "")
        assert result is True

        messages = queue.pop()
        assert len(messages) == 1
        assert messages[0] == ("", "")

    def test_none_values(self):
        """Test handling of None values"""
        queue = BoundedROSMessageQueue(maxsize=10)

        result = queue.push(None, None)
        assert result is True

        messages = queue.pop()
        assert len(messages) == 1
        assert messages[0] == (None, None)
