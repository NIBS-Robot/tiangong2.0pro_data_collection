import rclpy
from rclpy.node import Node
from std_msgs.msg import Header
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped, Pose, Point, Quaternion
from astrabot_msgs.srv import TrajectoryCommand
from rclpy.time import Time

class TrajectoryClient(Node):
    def __init__(self):
        super().__init__('trajectory_client')
        self.cli = self.create_client(TrajectoryCommand, 'trajectory_command_mpc')
        while not self.cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('service not available, waiting again...')

    def send_request(self):
        req = TrajectoryCommand.Request()
        
        # 设置header
        req.header = Header()
        req.header.stamp = self.get_clock().now().to_msg()
        req.header.frame_id = 'base_link'
        
        # 设置控制名称
        req.ctrl_name = 'right_arm'
        
        # 设置优先级
        req.ctrl_priority = 0
        
        # 设置控制链和轨迹
        req.ctrl_chain = ['right', 'left']
        
        # 创建轨迹
        right_path = Path()
        right_path.header = req.header

        toRightMarker = True
        toLeftMarker = True
        
        toRightMarker = False
        toLeftMarker = False

        # 第一个点
        right_pose1 = PoseStamped()
        right_pose1.header = Header()
        right_pose1.header.stamp = Time(seconds=0).to_msg()
        if toRightMarker:
          right_pose1.pose.position = Point(x=-0.09, y=-0.266, z=0.583)
          right_pose1.pose.orientation = Quaternion(x=0.0, y=1.0, z=0.0, w=0.0)
        else:
          right_pose1.pose.position = Point(x=0.35, y=-0.30, z=0.90)
        #   right_pose1.pose.position = Point(x=0.14, y=-0.25, z=0.768)
          right_pose1.pose.orientation = Quaternion(x=-0.50, y=0.50, z=-0.50, w=0.50)
        
        # 第二个点
        right_pose2 = PoseStamped()
        right_pose2.header = Header()
        right_pose2.header.stamp = Time(seconds=3).to_msg()
        if toRightMarker:
          right_pose2.pose.position = Point(x=0.35, y=-0.30, z=0.90)
        #   right_pose2.pose.position = Point(x=0.14, y=-0.25, z=0.768)
          right_pose2.pose.orientation = Quaternion(x=-0.50, y=0.50, z=-0.50, w=0.50)
        else:
          right_pose2.pose.position = Point(x=-0.09, y=-0.266, z=0.583)
          right_pose2.pose.orientation = Quaternion(x=0.0, y=1.0, z=0.0, w=0.0)
        
        # 添加到路径
        right_path.poses = [right_pose1, right_pose2]
        
        # 创建轨迹
        left_path = Path()
        left_path.header = req.header
        
        # 第一个点
        left_pose1 = PoseStamped()
        left_pose1.header = Header()
        left_pose1.header.stamp = Time(seconds=0).to_msg()
        if toLeftMarker:
          left_pose1.pose.position = Point(x=-0.09, y=0.266, z=0.583)
          left_pose1.pose.orientation = Quaternion(x=1.0, y=0.0, z=0.0, w=0.0)
        else:
          left_pose1.pose.position = Point(x=0.35, y=0.30, z=0.90)
          left_pose1.pose.orientation = Quaternion(x=-0.50, y=0.50, z=-0.50, w=0.50)
        
        # 第二个点
        left_pose2 = PoseStamped()
        left_pose2.header = Header()
        left_pose2.header.stamp = Time(seconds=3).to_msg()
        if toLeftMarker:
          left_pose2.pose.position = Point(x=0.35, y=0.30, z=0.90)
          left_pose2.pose.orientation = Quaternion(x=-0.50, y=0.50, z=-0.50, w=0.50)
        else:
          left_pose2.pose.position = Point(x=-0.09, y=0.266, z=0.583)
          left_pose2.pose.orientation = Quaternion(x=1.0, y=0.0, z=0.0, w=0.0)
        
        # 添加到路径
        left_path.poses = [left_pose1, left_pose2]
        
        # 添加到请求
        req.ctrl_pose = [right_path, left_path]
        
        # 发送请求
        self.future = self.cli.call_async(req)
        
        # 等待结果
        rclpy.spin_until_future_complete(self, self.future)
        
        # 返回结果
        return self.future.result()

def main(args=None):
    rclpy.init(args=args)
    client = TrajectoryClient()
    response = client.send_request()
    client.get_logger().info(f'Result: {response.success}, Message: {response.message}')
    client.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
