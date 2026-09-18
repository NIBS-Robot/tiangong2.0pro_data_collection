import rclpy
from rclpy.node import Node
import dora
from std_msgs.msg import String
import json
import os
import threading
from typing import Dict, Any, List, Tuple

class ROS2ToDoraBridge:
    """
    Bridge a ROS2 topic into Dora dataflow.
    Same pattern as robot_control_node: main thread runs for event in dora_node, send_output only on main thread;
    ROS2 callback only enqueues data; main thread drains queue and sends on each tick/stop.
    """

    def __init__(self):
        rclpy.init()
        self.ros2_node = Node("ros2_to_dora_bridge")
        self.dora_node = dora.Node()
        self._load_config()
        self._setup_subscriptions()
        self._pending: List[Tuple[str, bytes]] = []
        self._pending_lock = threading.Lock()
        self._spin_thread = threading.Thread(target=self._ros2_spin)
        self._spin_thread.daemon = True
        self._spin_thread.start()
        self.ros2_node.get_logger().info(
            f'ROS2 to Dora bridge started\n'
            f'  ROS2 Topic: {self.ros2_topic}\n'
            f'  Dora Output ID: {self.dora_output_id}'
        )

    def _load_config(self):
        self.ros2_topic = 'task_instruction/skill_instruction'
        self.dora_output_id = 'task_instruction/skill_instruction'
        self.msg_type = 'std_msgs/String'
        if 'ROS2_TOPIC' in os.environ:
            self.ros2_topic = os.environ['ROS2_TOPIC']
        if 'DORA_OUTPUT_ID' in os.environ:
            self.dora_output_id = os.environ['DORA_OUTPUT_ID']
        if 'MSG_TYPE' in os.environ:
            self.msg_type = os.environ['MSG_TYPE']

    def _setup_subscriptions(self):
        self.subscription = self.ros2_node.create_subscription(
            String,
            self.ros2_topic,
            self._ros2_callback,
            10
        )

    def _ros2_callback(self, msg: String):
        """ROS2 callback (spin thread): only enqueue; do not send_output in this thread."""
        try:
            if hasattr(msg, 'data'):
                dora_data = msg.data.encode('utf-8')
            else:
                dora_data = json.dumps(self._msg_to_dict(msg)).encode('utf-8')
            print(f'Sending data to Dora: {dora_data}')
            with self._pending_lock:
                self._pending.append((self.dora_output_id, dora_data))
        except Exception as e:
            self.ros2_node.get_logger().error(f'Error forwarding message: {str(e)}')

    def _drain_pending_and_send(self) -> None:
        """Drain queue and send_output on main thread (same thread semantics as robot_control_node)."""
        with self._pending_lock:
            to_send = self._pending[:]
            self._pending.clear()
        for oid, data in to_send:
            self.dora_node.send_output(oid, data)

    def _msg_to_dict(self, msg: Any) -> Dict[str, Any]:
        if hasattr(msg, '__slots__'):
            result = {}
            for slot in msg.__slots__:
                value = getattr(msg, slot)
                if hasattr(value, '__slots__') or isinstance(value, list):
                    result[slot] = self._msg_to_dict(value)
                else:
                    result[slot] = value
            return result
        elif isinstance(msg, list):
            return [self._msg_to_dict(item) for item in msg]
        else:
            return msg

    def _ros2_spin(self):
        try:
            rclpy.spin(self.ros2_node)
        except Exception:
            pass

    def run(self):
        """Main thread runs Dora event loop (same as robot_control_node); on each event drain ROS2 queue and send_output, then handle stop."""
        try:
            for event in self.dora_node:
                if event.get("type") != "INPUT":
                    continue
                # On every event (tick or stop), drain queue and send so send_output runs on main thread
                self._drain_pending_and_send()
                if event.get("id") == "stop":
                    break
        except KeyboardInterrupt:
            pass
        finally:
            rclpy.shutdown()
            self._spin_thread.join(timeout=2.0)
            try:
                self.ros2_node.destroy_node()
            except Exception:
                pass
            print("ROS2 to Dora bridge closed")

def main():
    bridge = ROS2ToDoraBridge()
    bridge.run()

if __name__ == '__main__':
    main()
