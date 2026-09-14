#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import json
import math
import time

class CircularTrajectoryPublisher(Node):
    def __init__(self):
        super().__init__('circular_trajectory_publisher')
        self.publisher = self.create_publisher(String, '/reference/pose', 10)
        self.timer = self.create_timer(1.0/200.0, self.timer_callback)  # 200Hz
        
        # 圆形轨迹参数
        self.center = [0.27, 0.30, 0.95]  # 圆心
        self.radius = 0.15  # 半径
        self.angular_speed =0.5 / self.radius  # 角速度 (rad/s)
        self.start_time = time.time()
        
        # 用于速度计算
        self.last_time = time.time()
        self.last_y = 0.0
        self.last_z = 0.0
        # 用于log打印频率控制
        self.last_log_time = time.time()
        
    def timer_callback(self):
        # 计算当前时间
        current_time = time.time() - self.start_time
        
        # 计算当前角度
        angle = self.angular_speed * current_time
        
        # 计算当前位置
        x = self.center[0]
        y = self.center[1] + self.radius * math.sin(angle)
        z = self.center[2] + self.radius * math.cos(angle)
        
        # 计算速度
        current_time_real = time.time()
        dt = current_time_real - self.last_time
        if dt > 0:
            vy = (y - self.last_y) / dt
            vz = (z - self.last_z) / dt
            speed = math.sqrt(vy*vy + vz*vz)
            # 每秒2次打印log
            if current_time_real - self.last_log_time >= 0.5:
                self.get_logger().info(f'当前速度: {speed:.3f} m/s')
                self.last_log_time = current_time_real
        self.last_time = current_time_real
        self.last_y = y
        self.last_z = z
        
        # 创建消息
        msg_data = {
            "left_arm": {
                "position": [x, y, z],
                "orientation": [-0.50, 0.50, -0.50, 0.50]  # 四元数，这里使用单位四元数
            },
            "right_arm": {
                "position": [x, -y, z],
                "orientation": [-0.50, 0.50, -0.50, 0.50]  # 四元数，这里使用单位四元数
            }
        }
        
        # 发布消息
        msg = String()
        msg.data = json.dumps(msg_data)
        self.publisher.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = CircularTrajectoryPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
