
import time
import numpy as np
from scipy.spatial.transform import Rotation
from robot_data_collection.node.teleop.utils.transform import Transform
from robot_data_collection.node.teleop.smoother import Smoother
import threading
class TeleopProcessor:
    def __init__(self, config):
        self.smoother_config = config["smoother"]
        if self.smoother_config["use_smoother"]:
            self.smoother = {
                    'right': [Smoother(self.smoother_config, smoother_type="bezier") for _ in range(6)],
                    'left': [Smoother(self.smoother_config, smoother_type="bezier") for _ in range(6)],
                    'head': [Smoother(self.smoother_config, smoother_type="bezier") for _ in range(6)]
                }
        # self.print_latency = config["print_latency"]
        self.print_latency = False
        if self.print_latency:
            import ntplib
            self.time_offset = 0
            self.last_print_time = .0
            self.ntp_client = ntplib.NTPClient()
            self.sync_system_time_thread = threading.Thread(target=self.sync_system_time)
            self.sync_system_time_thread.start()
            
        self.button_toggle_state = {
            "A": False,
            "B": False,
            "X": False,
            "Y": False,
            "JS_right": False,
            "JS_left": False,
        }
        self.button_prev_state = {
            "A": False,
            "B": False,
            "X": False,
            "Y": False,
            "JS_right": False,
            "JS_left": False,
        }
        self.dora_data = {
            # Function specific outputs
            "teleop_follow_right": None,
            "teleop_follow_left": None,
            "teleop_record": None,
            "teleop_gohome": None,
            "teleop_emergency_stop": None,
            # Actions: pose + quat + gripper =  3 + 4 + 1
            "Action_R": None,
            "Action_L": None,
            "Action_Head": None,
            # Buttons: Boolean
            "Button_A": None,
            "Button_B": None,
            "Button_X": None,
            "Button_Y": None,
            "Button_RJS": None,
            "Button_LJS": None,
            # Axes: Float
            "Axis_Trigger_R": None,
            "Axis_Trigger_L": None,
            "Axis_Gripper_R": None,
            "Axis_Gripper_L": None,
            "Axis_RJS": None,
            "Axis_LJS": None,
        }

    def process_message(self, message, part: str):
        # HEADER|LENGTH|DATA|TIMESTAMP|VRIP|VRPORT|CHECKSUM|END

        if message == "":
            return
        raw_split_data = message.split("|")
        if len(raw_split_data) > 2:
            data = raw_split_data[2]
        else:
            data = raw_split_data
        timestamp = raw_split_data[3]
        if self.print_latency:
            current_time = time.time() * 1000 + self.time_offset
            latency = current_time - float(timestamp)
            if current_time - self.last_print_time >= 2000:
                print(f"Latency: {latency:.2f} ms")
                self.last_print_time = current_time

        split_data = data.strip().split(";")
        if part == "right":
            Action_right = self.smooth(self.parse_array(split_data[0]), "right")
                
            self.dora_data["Axis_Trigger_R"] = float(split_data[4])
            self.dora_data["Axis_Gripper_R"] = float(split_data[5])
            self.dora_data["Axis_RJS"] = self.parse_array(split_data[6])
            # self.dora_data["Action_R"] = np.array(Action_right.tolist() + [1 if self.dora_data["Axis_Trigger_R"] > 0.5 else 0])
            self.dora_data["Action_R"] = np.array(Action_right.tolist() + [self.dora_data["Axis_Trigger_R"]])
            self.dora_data["Button_A"] = split_data[1].strip() == "1" 
            self.dora_data["Button_B"] = split_data[2].strip() == "1"
            self.dora_data["Button_RJS"] = split_data[3].strip() == "1"
            
            self.dora_data["teleop_follow_right"] = self.dora_data["Axis_Gripper_R"] >= 0.5
            self.dora_data["teleop_record"] = self.prase_toggle_button(self.dora_data["Button_A"], "A")         
            
        elif part == "left":
            Action_left = self.smooth(self.parse_array(split_data[0]), "left")
                
            self.dora_data["Axis_Trigger_L"] = float(split_data[4])
            self.dora_data["Axis_Gripper_L"] = float(split_data[5])
            self.dora_data["Axis_LJS"] = self.parse_array(split_data[6])
            # self.dora_data["Action_L"] = np.array(Action_left.tolist() + [1 if self.dora_data["Axis_Trigger_L"] > 0.5 else 0])
            self.dora_data["Action_L"] = np.array(Action_left.tolist() + [self.dora_data["Axis_Trigger_L"]])
            self.dora_data["Button_X"] = split_data[1].strip() == "1" 
            self.dora_data["Button_Y"] = split_data[2].strip() == "1"
            self.dora_data["Button_LJS"] = split_data[3].strip() == "1"
            
            self.dora_data["teleop_follow_left"] = self.dora_data["Axis_Gripper_L"] >= 0.5
            
        elif part == "head":
            Action_head = self.smooth(self.parse_array(split_data[0]), "head")
            self.dora_data["Action_Head"] = np.array(Action_head.tolist() + [0])
        else:
            raise ValueError(f"Invalid part: {part}")
        
    def smooth(self, raw_data, part: str):
        if self.smoother_config["use_smoother"]:
            raw_trn = raw_data[:3]
            raw_rot = Rotation.from_quat(raw_data[3:]).as_euler("xyz").tolist()
            smoothed_trn = [self.smoother[part][i].filter(raw_trn[i]) for i in range(3)]
            smoothed_rot_euler = [self.smoother[part][i + 3].filter(raw_rot[i]) for i in range(3)]
            smoothed_rot = Rotation.from_euler("xyz", smoothed_rot_euler).as_quat().tolist()
            return np.array(smoothed_trn + smoothed_rot)
        else:
            return raw_data
        
    def prase_toggle_button(self, button: bool, button_name: str):  
        if button and (button is not self.button_prev_state[button_name]):
            self.button_toggle_state[button_name] = not self.button_toggle_state[button_name]
        self.button_prev_state[button_name] = button
        return self.button_toggle_state[button_name]

    def parse_Matrix(self, matrix: str):
        np_matrix = np.array(list(map(float, matrix.strip().split(",")))).reshape(4, 4)
        tf = Transform.from_matrix(np_matrix)
        return tf
    
    def parse_array(self, array: str):
        np_array = np.array(list(map(float, array.strip().split(","))))
        return np_array
    
    def sync_system_time(self):
        while True:
            print("syncing system time with NTP...")
            self.sync_system_time()
            time.sleep(600)
        
    # def sync_system_time(self):
    #     ntp_time = self.get_ntp_time()
    #     system_time = time.time() * 1000
    #     self.time_offset = ntp_time - system_time
    #     print(f"[Teleop] Local time: {system_time:.2f}ms, NTP time: {ntp_time:.2f}ms, offset: {self.time_offset:.2f}ms")
        
        
    def get_ntp_time(self):
        ntp_servers = ['pool.ntp.org', 'asia.pool.ntp.org', 'cn.pool.ntp.org', 'ntp1.aliyun.com', 'ntp2.aliyun.com', 'ntp3.aliyun.com', 'ntp4.aliyun.com', 
                    'ntp5.aliyun.com', 'ntp6.aliyun.com']
        for server in ntp_servers:
            try:
                response = self.ntp_client.request(server)
                return response.tx_time * 1000  # Convert seconds to milliseconds
            except Exception as e:
                print(f"Failed to get time from {server}: {e}")
        raise RuntimeError("All NTP servers failed")