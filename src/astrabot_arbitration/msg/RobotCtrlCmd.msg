# RobotCtrlCmd.msg

std_msgs/Header header

string ctrl_name

# default = 0, Usually use the default is sufficient
int32 ctrl_priority

string[] ctrl_chain
geometry_msgs/PoseStamped[] ctrl_pose




# ------------------ #
string HUMAN_INTERV = "human_intervention"
string REMOTE_CTRL = "remote_ctrl"
string AUTO_CTRL = "automated_ctrl"
string POLICY_CTRL = "policy_ctrl"

# ------------------ #
string LEFT_ARM = "left_arm"
string RIGHT_ARM = "right_arm"
string TRUNK = "trunk"
string CHASSIS = "chassis"