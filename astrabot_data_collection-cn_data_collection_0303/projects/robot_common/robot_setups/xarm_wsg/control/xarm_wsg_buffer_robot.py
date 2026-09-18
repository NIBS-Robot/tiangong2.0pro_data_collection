"""
Author: Zhexin Shen jefferyshen1015@gmail.com
Description: Xarm-wsg robot interface with buffer control for gripper actions.
"""

import time
import numpy as np
from typing import Dict
import logging
import multiprocessing as mp
from queue import Empty
from robot_common.robot_setups.xarm_wsg.control.xarm_robot import XarmRobot
from robot_common.robot_setups.xarm_wsg.control.wsg_binary_driver import WSGBinaryDriver

logger = logging.getLogger(__name__)

class SimpleGripperController(mp.Process):
    """Simple buffered controller for WSG gripper"""
    def __init__(
        self,
        hostname: str,
        port: int = 1000,
        frequency: int = 30,
        move_max_speed: float = 200.0
    ):
        super().__init__()
        self.hostname = hostname
        self.port = port
        self.frequency = frequency
        self.move_max_speed = move_max_speed
        
        # Communication channels
        self.command_queue = mp.Queue()
        self.state_queue = mp.Queue()
        self.ready_event = mp.Event()
        self._stop_event = mp.Event()

    def schedule_waypoint(self, pos: float, target_time: float):
        """Schedule a gripper position"""
        self.command_queue.put(('move', (pos, target_time)))

    def get_state(self):
        """Get latest gripper state"""
        try:
            while not self.state_queue.empty():
                state = self.state_queue.get_nowait()
            return state
        except Empty:
            return None

    def stop(self):
        """Stop the controller"""
        self._stop_event.set()
        self.command_queue.put(('stop', None))
        self.join()

    def run(self):
        """Main control loop"""
        try:
            with WSGBinaryDriver(hostname=self.hostname, port=self.port) as wsg:
                # Initialize gripper
                wsg.ack_fault()
                wsg.homing(positive_direction=True, wait=True)
                
                # Get initial state
                info = wsg.script_query()
                current_pos = info['position']
                target_pos = current_pos
                
                self.ready_event.set()
                
                while not self._stop_event.is_set():
                    # Process commands
                    try:
                        while not self.command_queue.empty():
                            cmd, data = self.command_queue.get_nowait()
                            if cmd == 'move':
                                target_pos, _ = data
                            elif cmd == 'stop':
                                break
                    except Empty:
                        pass
                    
                    # Command gripper
                    info = wsg.script_position_pd(
                        position=target_pos,
                        velocity=self.move_max_speed
                    )
                    
                    # Update state
                    state = {
                        'gripper_position': info['position'],
                        'timestamp': time.time()
                    }
                    
                    # Clear old states and put new state
                    while not self.state_queue.empty():
                        try:
                            self.state_queue.get_nowait()
                        except Empty:
                            break
                    self.state_queue.put(state)
                    
                    # Maintain frequency
                    time.sleep(1.0 / self.frequency)
                    
        except Exception as e:
            logger.error(f"Gripper controller error: {e}")
        finally:
            self.ready_event.set()

class XarmWsgBufferRobot(XarmRobot):
    """Robot with buffered gripper control."""

    def __init__(
        self,
        xarm_ip: str,
        enable_wsg=False,
        wsg_ip: str = "192.168.1.20",
        wsg_port: int = 1000,
        is_radian: bool = True,
        wsg_frequency: int = 300,
        wsg_move_max_speed: float = 200.0,
    ):
        super().__init__(xarm_ip, is_radian)
        self.enable_wsg = enable_wsg
        if enable_wsg:
            self.wsg = SimpleGripperController(
                hostname=wsg_ip,
                port=wsg_port,
                frequency=wsg_frequency,
                move_max_speed=wsg_move_max_speed
            )
        self.last_gripper_position = 110.0
        self.last_gripper_command_time = time.time()

    def activation(self):
        """Activate both xarm and wsg gripper."""
        super().activation()
        if self.enable_wsg:
            logger.info("[XarmWsgBufferRobot] Activating wsg controller")
            self.wsg.start()
            while not self.wsg.ready_event.is_set():
                time.sleep(0.1)

    def reset(self):
        """Reset both xarm and wsg gripper."""
        super().reset()
        if self.enable_wsg:
            try:
                target_time = time.time() + 1.0
                self.wsg.schedule_waypoint(pos=110.0, target_time=target_time)
                self.last_gripper_position = 110.0
                self.last_gripper_command_time = target_time
            except Exception as e:
                logger.warning(f"Failed to reset wsg: {e}")

    def set_new_origin(self):
        """Set new origin for both xarm and wsg gripper."""
        super().set_new_origin()
        if self.enable_wsg:
            try:
                target_time = time.time() + 0.1
                self.wsg.schedule_waypoint(
                    pos=self.last_gripper_position, 
                    target_time=target_time
                )
                self.last_gripper_command_time = target_time
            except Exception as e:
                logger.warning(f"Failed to set new origin for wsg: {e}")

    def close(self):
        """Close both xarm and wsg gripper."""
        super().close()
        if self.enable_wsg:
            logger.info("[XarmWsgBufferRobot] Closing wsg controller")
            self.wsg.stop()

    def teleop_convert(self, tf):
        """Takes in raw Quest3 teleop action, processes it and returns actual action.

        Args:
            tf (np.ndarray): (8,): (x, y, z, qx, qy, qz, qw, gripper_position)

        Returns:
            next_ee_pose (np.ndarray): (7,): (x, y, z, roll, pitch, yaw, gripper_position)
        """
        gripper = tf[7:]
        next_ee_pose = super().teleop_convert(tf[:7])
        return np.concatenate([next_ee_pose, gripper])

    def step(self, action: np.ndarray):
        """Step the robot and gripper with buffered control
        
        Args:
            action (np.ndarray): (7,): (x, y, z, roll, pitch, yaw, gripper_position)
        """
        super().step(action[:6])
        
        if self.enable_wsg:
            gripper_position = int(110 - 108 * action[6])
            target_time = max(time.time() + 0.01, self.last_gripper_command_time + 0.01)
            
            self.wsg.schedule_waypoint(
                pos=float(gripper_position),
                target_time=target_time
            )
            self.last_gripper_command_time = target_time
            
            try:
                state = self.wsg.get_state()
                if state is not None:
                    self.last_gripper_position = state['gripper_position']
            except Exception as e:
                logger.warning(f"Failed to get gripper state: {e}")

    def get_state(self) -> Dict[str, np.ndarray]:
        """Get the current state of both xarm and wsg gripper.

        Returns:
            Dict[str, np.ndarray]: {
                "ee_pose": (6,), 
                "joint_angle": (7,), 
                "gripper_position": (1,)
            }
        """
        state = super().get_state()
        
        if self.enable_wsg:
            try:
                gripper_state = self.wsg.get_state()
                if gripper_state is not None:
                    self.last_gripper_position = gripper_state['gripper_position']
            except Exception as e:
                logger.warning(f"Failed to get gripper state: {e}")
        
        state["gripper_position"] = np.array([self.last_gripper_position])
        return state
