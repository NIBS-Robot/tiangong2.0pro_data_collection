import os
import rclpy
from rclpy.node import Node
import dora
from std_msgs.msg import Bool, Float64MultiArray
from geometry_msgs.msg import TwistStamped
import threading


class DoraToROS2Response:
    """Subscribe to Dora input events and publish to ROS2 topics."""

    def __init__(self):
        rclpy.init()
        self.ros2_node = Node("dora_to_ros2_response")
        self.dora_node = dora.Node()

        # Publish /task_finished
        self.task_finished_publisher = self.ros2_node.create_publisher(
            Bool, "/task_finished", 10
        )
        # Publish /astrabot_neck_forward_controller/commands
        self.neck_cmd_publisher = self.ros2_node.create_publisher(
            Float64MultiArray, "/astrabot_neck_forward_controller/commands", 10
        )
        # Publish /ecu/cmd_vel when send_ecu_cmd is True (joystick control).
        # Robots without a chassis (Tiangong 2 Pro) set CHASSIS_CMD_ENABLE=0 so
        # this node does not add a second publisher on the MPC/MRT node's topic.
        self.chassis_cmd_enable = bool(int(os.getenv("CHASSIS_CMD_ENABLE", 1)))
        self.cmd_vel_publisher = (
            self.ros2_node.create_publisher(TwistStamped, "/ecu/cmd_vel", 10)
            if self.chassis_cmd_enable
            else None
        )
        self._running = True

        # Whether to send chassis velocity commands (toggled by chassis_control_toggle)
        self.send_ecu_cmd = False
        # Joystick -> velocity for 30Hz timer (same limits as teleop_keyboard)
        self._max_linear_vel = 0.3   # m/s
        self._max_angular_vel = 0.4  # rad/s
        self._joy_lock = threading.Lock()
        self._last_linear_vel = 0.0
        self._last_angular_vel = 0.0
        self._joy_deadzone = 0.05

        # 30Hz timer: publish /ecu/cmd_vel when send_ecu_cmd is True
        self._cmd_vel_timer = (
            self.ros2_node.create_timer(1.0 / 30.0, self._cmd_vel_timer_callback)
            if self.chassis_cmd_enable
            else None
        )
        self._spin_thread = threading.Thread(target=self._ros2_spin)
        self._spin_thread.daemon = True
        self._spin_thread.start()

        self.ros2_node.get_logger().info(
            "Dora to ROS2 response started. ROS2 topics (publish): /task_finished"
            + (", /ecu/cmd_vel (when send_ecu_cmd enabled)" if self.chassis_cmd_enable else " (chassis cmd disabled)")
        )

    def _ros2_spin(self):
        try:
            rclpy.spin(self.ros2_node)
        except Exception:
            pass

    def _cmd_vel_timer_callback(self):
        """30Hz: publish joystick velocity when send_ecu_cmd is True, else publish zero."""
        if not self._running or self.cmd_vel_publisher is None:
            return
        twist = TwistStamped()
        twist.header.stamp = self.ros2_node.get_clock().now().to_msg()
        twist.header.frame_id = "chassis_remote_ctrl"
        with self._joy_lock:
            if self.send_ecu_cmd:
                twist.twist.linear.x = float(self._last_linear_vel)
                twist.twist.angular.z = float(self._last_angular_vel)
            else:
                twist.twist.linear.x = 0.0
                twist.twist.angular.z = 0.0
        twist.twist.linear.y = 0.0
        twist.twist.linear.z = 0.0
        twist.twist.angular.x = 0.0
        twist.twist.angular.y = 0.0
        self.cmd_vel_publisher.publish(twist)

    def _handle_event(self, event):
        if event.get("type") != "INPUT":
            return True

        event_id = event.get("id")
        if event_id == "done":
            try:
                msg = Bool()
                msg.data = True
                self.task_finished_publisher.publish(msg)
                self.ros2_node.get_logger().info("Published task_finished: True")
            except Exception as e:
                self.ros2_node.get_logger().error(f"Error publishing task_finished: {e}")
        elif event_id == "head_up":
            try:
                msg = Float64MultiArray()
                msg.data = [0.4, 0.0]
                self.neck_cmd_publisher.publish(msg)
                self.ros2_node.get_logger().info("Published head_up command: [0.4, 0.0]")
            except Exception as e:
                self.ros2_node.get_logger().error(f"Error publishing head_up: {e}")
        elif event_id == "head_down":
            try:
                msg = Float64MultiArray()
                msg.data = [0.6, 0.0]
                self.neck_cmd_publisher.publish(msg)
                self.ros2_node.get_logger().info("Published head_down command: [0.6, 0.0]")
            except Exception as e:
                self.ros2_node.get_logger().error(f"Error publishing head_down: {e}")
        elif event_id == "chassis_linear":
            # Left stick: chassis forward/back (linear velocity)
            try:
                value = event.get("value")
                if value is not None and len(value) > 0:
                    data = value[0].as_py()
                    y = float(data[1]) if len(data) > 1 else 0.0
                    if abs(y) < self._joy_deadzone:
                        y = 0.0
                    with self._joy_lock:
                        self._last_linear_vel = max(-1.0, min(1.0, y)) * self._max_linear_vel
            except Exception as e:
                print(f"Error handling chassis_linear: {e}")
        elif event_id == "chassis_angular":
            # Right stick: chassis rotation (angular velocity)
            try:
                value = event.get("value")
                if value is not None and len(value) > 0:
                    data = value[0].as_py()
                    x = float(data[0]) if len(data) > 0 else 0.0
                    if abs(x) < self._joy_deadzone:
                        x = 0.0
                    with self._joy_lock:
                        self._last_angular_vel = max(-1.0, min(1.0, -x)) * self._max_angular_vel
                else:
                    print("chassis_angular: (empty)")
            except Exception as e:
                print(f"Error handling chassis_angular: {e}")
        elif event_id == "chassis_control_toggle":
            # Enable/disable chassis control
            try:
                value = event.get("value")
                if value is not None and len(value) > 0:
                    data = value[0].as_py()
                    if data is True:
                        self.send_ecu_cmd = not self.send_ecu_cmd
                        print(f"Chassis control: {'enabled' if self.send_ecu_cmd else 'disabled'}")
                else:
                    print("chassis_control_toggle: (empty)")
            except Exception as e:
                print(f"Error handling chassis_control_toggle: {e}")
        elif event_id == "stop":
            self._running = False
            return False
        return True

    def run(self):
        try:
            for event in self.dora_node:
                if not self._handle_event(event):
                    break
        except KeyboardInterrupt:
            pass
        finally:
            self._running = False
            print("Dora to ROS2 response stopped")
            # Shutdown first so spin thread exits, then destroy_node to avoid SIGABRT
            rclpy.shutdown()
            self._spin_thread.join(timeout=2.0)
            self.ros2_node.destroy_node()


def main():
    node = DoraToROS2Response()
    node.run()


if __name__ == "__main__":
    main()
