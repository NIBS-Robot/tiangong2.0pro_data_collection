#!/usr/bin/env python3
import subprocess
import signal
import sys
import time
import os
import rclpy
from rclpy.node import Node
from bodyctrl_msgs.msg import CmdSetMotorPosition, SetMotorPosition


class ArmControl(Node):
    def __init__(self):
        super().__init__('arm_control')
        self.cfg = self._load_config()
        self.running = True
        self.arm_pub = self.create_publisher(
            CmdSetMotorPosition, 
            self.cfg['ros_topic'], 
            10
        )
        self.run()

    def _load_config(self):
        """加载配置，兼容动态用户目录"""
        home_dir = os.path.expanduser('~')
        return {
            'left_joints': [11, 12, 13, 14, 15, 16, 17],
            'right_joints': [21, 22, 23, 24, 25, 26, 27],
            'cycles': 1,
            'speed': 0.2,
            'current': 5.0,
            'step_delay': 1.0,
            'action_delay': 1.0,
            'move_pos': {
                11: -0.5, 12: 0.3, 13: -0.8, 14: -0.4,
                15: 0.8, 16: -0.6, 17: -1.0,
                21: -0.8, 22: -0.3, 23: 0.8, 24: -0.4,
                25: -0.8, 26: -0.6, 27: 1.0
            },
            'safe_pos': {
                11: 0.0, 12: 0.1, 13: 0.0, 14: 0.0,
                15: 0.0, 16: 0.0, 17: 0.0,
                21: 0.0, 22: -0.1, 23: 0.0, 24: 0.0,
                25: 0.0, 26: 0.0, 27: 0.0
            },
            'ros_topic': '/arm/cmd_pos',
            'ros2_ws': f"{home_dir}/ros2ws/install/setup.bash",
            'arm_log': f"{home_dir}/arm_control.log",
            'pid_file': '/tmp/arm_pid.tmp'
        }

    def run(self):
        """主控制流程：等待控制器→执行循环→安全退出"""
        try:
            if not self._wait_for_controller():
                self.get_logger().error("控制器连接失败（15秒超时）")
                self._emergency_stop()
                
            for i in range(self.cfg['cycles']):
                if not self.running:
                    break
                self.get_logger().info(f"\n===== 第{i+1}/{self.cfg['cycles']}次循环 =====")
                
                # 双臂运动到目标位置
                self._move_arms('move_pos', "运动位置")
                print(f"123123{self.cfg['step_delay']}")
                time.sleep(self.cfg['step_delay'])
                
                # 双臂回归安全位置
                self._move_arms('safe_pos', "安全位置")
                if i < self.cfg['cycles'] - 1:
                    time.sleep(self.cfg['step_delay'])
            
            self._normal_exit()
            
        except Exception as e:
            self.get_logger().error(f"运行异常: {str(e)}")
            self._emergency_stop()

    def _wait_for_controller(self, timeout=15):
        """等待控制器连接，打印实时等待状态"""
        start_time = time.time()
        self.get_logger().info(
            f"等待控制器连接（话题：{self.cfg['ros_topic']}，超时：{timeout}秒）\n"
            "提示：确保body_control驱动已手动启动！"
        )
        
        while self.running:
            elapsed = time.time() - start_time
            sub_count = self.arm_pub.get_subscription_count()
            
            # 打印等待进度（每1秒更新一次）
            self.get_logger().debug(f"等待进度：{elapsed:.1f}秒 | 当前订阅者数量：{sub_count}")
            
            if sub_count > 0:
                self.get_logger().info("控制器连接成功！")
                return True
            if elapsed > timeout:
                return False
            time.sleep(1)

    def _move_arms(self, pos_type, desc):
        """移动双臂到指定位置（含关节配置检查）"""
        pos_map = self.cfg[pos_type]
        cmd_msg = CmdSetMotorPosition()
        cmd_msg.header.stamp = self.get_clock().now().to_msg()
        cmd_msg.header.frame_id = 'arm'  # 符合ROS消息规范
        
        # 检查缺失的关节配置（避免漏控关节）
        missing_joints = []
        all_joints = self.cfg['left_joints'] + self.cfg['right_joints']
        for joint_id in all_joints:
            if joint_id not in pos_map:
                missing_joints.append(joint_id)
        
        if missing_joints:
            self.get_logger().error(f"缺失关节{pos_type}配置：{missing_joints}")
            self._emergency_stop()
        
        # 构建所有关节的控制指令
        for joint_id in all_joints:
            motor_cmd = SetMotorPosition()
            motor_cmd.name = joint_id
            motor_cmd.pos = pos_map[joint_id]
            motor_cmd.spd = self.cfg['speed']
            motor_cmd.cur = self.cfg['current']
            cmd_msg.cmds.append(motor_cmd)
        
        # 发布指令并等待动作完成
        print(f"cmd_msg: {cmd_msg}")
        self.arm_pub.publish(cmd_msg)
        self.get_logger().info(f"发布{desc}指令，共{len(cmd_msg.cmds)}个关节")
        time.sleep(self.cfg['action_delay'])

    def _normal_exit(self):
        """正常退出：规范释放ROS资源"""
        self.get_logger().info("所有循环执行完成，准备正常退出")
        self.destroy_publisher(self.arm_pub)
        self.destroy_node()
        rclpy.shutdown()
        sys.exit(0)

    def _emergency_stop(self):
        """紧急停止：强制所有关节回归安全位"""
        self.get_logger().fatal("触发紧急停止！强制所有关节回归安全位")
        try:
            self._move_arms('safe_pos', "紧急停止安全位置")
        except Exception as e:
            self.get_logger().error(f"紧急停止过程异常：{str(e)}")
        finally:
            self.destroy_publisher(self.arm_pub)
            self.destroy_node()
            rclpy.shutdown()
            sys.exit(1)

def arm_signal_handler(signal_num, frame):
    """处理Ctrl+C/SIGTERM中断信号，确保安全退出"""
    signal_name = signal.Signals(signal_num).name
    if 'node' in globals():
        node.running = False
        node.get_logger().info(f"收到{signal_name}信号，准备安全退出")
    else:
        print(f"收到{signal_name}信号，直接退出")
    sys.exit(0)


# 系统命令执行函数：支持忽略特定错误（仅用于清理rl_control）
def run_system_command(cmd_str, sudo=False, ignore_errors=False):
    try:
        # 构建sudo命令（若需要）
        if sudo:
            cmd_str = f"sudo -S {cmd_str}"
            input_data = '123\n'.encode()  # sudo密码（根据实际情况修改）
        else:
            input_data = None

        # 执行命令（启用shell模式）
        result = subprocess.run(
            cmd_str,
            shell=True,
            input=input_data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=False
        )

        # 处理执行结果
        stdout = result.stdout.decode('utf-8', errors='ignore').strip()
        stderr = result.stderr.decode('utf-8', errors='ignore').strip()

        # 仅在“不忽略错误”且“返回码非零”时退出
        if not ignore_errors and result.returncode != 0:
            print(f"❌ 命令执行失败：{cmd_str}")
            print(f"错误信息：{stderr if stderr else '无详细错误'}")
            sys.exit(1)

        # 打印友好提示
        if result.returncode == 0:
            print(f"✅ 命令执行成功：{cmd_str}")
            if stdout:
                print(f"命令输出：{stdout}")
        else:
            print(f"ℹ️  命令返回非零码（已忽略）：{cmd_str}")
            print(f"提示：{stderr if stderr else '未找到目标进程/资源'}")

        return result
    except Exception as e:
        print(f"❌ 命令执行异常：{str(e)}")
        sys.exit(1)


# -------------------------- 主入口函数（删除body_control启动逻辑） --------------------------
def main():
    # 1. 注册信号处理（响应Ctrl+C）
    signal.signal(signal.SIGINT, arm_signal_handler)
    signal.signal(signal.SIGTERM, arm_signal_handler)
    print("="*60)
    print("          双臂控制脚本启动（支持11-17/21-27关节）          ")
    print("="*60)

    # 2. 清理rl_control进程（避免冲突，允许进程不存在）
    print("\n【步骤1：清理冲突进程】")
    run_system_command("pkill rl_control", sudo=True, ignore_errors=True)

    # 3. 启动ARM控制节点（直接进入，无需启动body_control）
    print("\n【步骤2：启动ARM控制节点】")
    print("提示：请确保body_control驱动已手动启动，否则节点会超时退出！")
    global node
    try:
        rclpy.init(args=sys.argv)  # 初始化ROS2上下文
        node = ArmControl()        # 创建控制节点（自动执行run()）
        rclpy.spin(node)           # 自旋等待节点逻辑完成
    except Exception as e:
        print(f"❌ ARM节点启动失败：{str(e)}")
        rclpy.shutdown()
        sys.exit(1)


# -------------------------- 脚本入口 --------------------------
if __name__ == '__main__':
    main()
