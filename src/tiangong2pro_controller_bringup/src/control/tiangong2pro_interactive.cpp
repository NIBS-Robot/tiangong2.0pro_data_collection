#include "tiangong2pro_controller_bringup/tiangong2pro_interactive.hpp"


Tiangong2ProInteractive::Tiangong2ProInteractive(const std::string& node)
    : Node(node)
{
  right_server_ = std::make_shared<interactive_markers::InteractiveMarkerServer>("right_marker", this);
  left_server_ = std::make_shared<interactive_markers::InteractiveMarkerServer>("left_marker", this);
  base_server_ = std::make_shared<interactive_markers::InteractiveMarkerServer>("base_marker", this);
  trunk_server_ = std::make_shared<interactive_markers::InteractiveMarkerServer>("trunk_marker", this);
  publisher_ = create_publisher<std_msgs::msg::String>("/reference/pose", 10);
  createInteractiveMarkers();
}



void Tiangong2ProInteractive::createInteractiveMarkers()
{
	// Right Arm Marker
	auto right_marker = createMarker(
		"base_link",
		"Goal",
		// {-0.01, -0.160, 0.44},
		// {0, 0, 1, 0}
		{0.35, -0.30, 0.90},
		{-0.50, 0.50, -0.50, 0.50}
	);
	right_server_->insert(right_marker);
	right_server_->setCallback(right_marker.name,
		std::bind(&Tiangong2ProInteractive::rightProcessFeedback, 
							this, 
							std::placeholders::_1));
	right_server_->applyChanges();

	// Left Arm Marker
	auto left_marker = createMarker(
		"base_link",
		"Goal",
		// {-0.01, 0.158, 0.44},
		// {0.002, 1, 0, 0}
		{0.35, 0.30, 0.90},
		{-0.50, 0.50, -0.50, 0.50}
	);
	left_server_->insert(left_marker);
	left_server_->setCallback(left_marker.name,
		std::bind(&Tiangong2ProInteractive::leftProcessFeedback, 
							this, 
							std::placeholders::_1));
	left_server_->applyChanges();

	// Base Marker
	auto base_marker = createMarker(
		"map",
		"Goal",
		{0.0, 0.0, 0.0},
		{1, 0, 0, 0}
	);
	base_server_->insert(base_marker);
	base_server_->setCallback(base_marker.name,
		std::bind(&Tiangong2ProInteractive::baseProcessFeedback, 
							this, 
							std::placeholders::_1));
	base_server_->applyChanges();

	// Trunk Marker
	auto trunk_marker = createMarker(
		"base_link",
		"Goal",
		// {0.0, 0.0, 0.949},
		{-0.088, 0.0, 0.961},
		{1, 0, 0, 0}
	);
	trunk_server_->insert(trunk_marker);
	trunk_server_->setCallback(trunk_marker.name,
		std::bind(&Tiangong2ProInteractive::trunkProcessFeedback, 
							this, 
							std::placeholders::_1));
	trunk_server_->applyChanges();
}

visualization_msgs::msg::InteractiveMarker Tiangong2ProInteractive::createMarker(
	const std::string& base_frame,
    const std::string& name,
    const std::array<double, 3>& position,
    const std::array<double, 4>& orientation)
{
  visualization_msgs::msg::InteractiveMarker marker;
  marker.header.frame_id = base_frame;//"base_footprint_link";
  marker.name = name;
  marker.scale = 0.15;

  marker.pose.position.x = position[0];
  marker.pose.position.y = position[1];
  marker.pose.position.z = position[2];
  
  marker.pose.orientation.w = orientation[0];
  marker.pose.orientation.x = orientation[1];
  marker.pose.orientation.y = orientation[2];
  marker.pose.orientation.z = orientation[3];

  // Create cube marker
  visualization_msgs::msg::Marker cube_marker;
  cube_marker.type = visualization_msgs::msg::Marker::CUBE;
  cube_marker.scale.x = cube_marker.scale.y = cube_marker.scale.z = 0.1;
  cube_marker.color.r = cube_marker.color.g = cube_marker.color.b = 0.5;
  cube_marker.color.a = 0.5;

  // Create control
  visualization_msgs::msg::InteractiveMarkerControl control;
  control.always_visible = true;
  control.markers.push_back(cube_marker);
  control.interaction_mode = visualization_msgs::msg::InteractiveMarkerControl::MOVE_ROTATE_3D;
  marker.controls.push_back(control);

  // Create axis controls
  const std::array<std::string, 3> axes = {"x", "y", "z"};
  for (const auto& axis : axes)
	{
    visualization_msgs::msg::InteractiveMarkerControl rotate_control;
    rotate_control.name = "rotate_" + axis;
    rotate_control.interaction_mode = visualization_msgs::msg::InteractiveMarkerControl::ROTATE_AXIS;
    
    if (axis == "x") {
      rotate_control.orientation.w = 1.0;
      rotate_control.orientation.x = 1.0;
      rotate_control.orientation.y = 0.0;
      rotate_control.orientation.z = 0.0;
    } else if (axis == "y") {
      rotate_control.orientation.w = 1.0;
      rotate_control.orientation.x = 0.0;
      rotate_control.orientation.y = 1.0;
      rotate_control.orientation.z = 0.0;
    } else {  // z
      rotate_control.orientation.w = 1.0;
      rotate_control.orientation.x = 0.0;
      rotate_control.orientation.y = 0.0;
      rotate_control.orientation.z = 1.0;
    }
    marker.controls.push_back(rotate_control);

    visualization_msgs::msg::InteractiveMarkerControl move_control;
    move_control.name = "move_" + axis;
    move_control.interaction_mode = visualization_msgs::msg::InteractiveMarkerControl::MOVE_AXIS;
    marker.controls.push_back(move_control);
  }
  return marker;
}


void Tiangong2ProInteractive::rightProcessFeedback(
	std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback)
{
	publishRightPoses(feedback);
}

void Tiangong2ProInteractive::leftProcessFeedback(
	std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback)
{
	publishLeftPoses(feedback);
}

void Tiangong2ProInteractive::baseProcessFeedback(
	std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback)
{
	publishBasePoses(feedback);
}

void Tiangong2ProInteractive::trunkProcessFeedback(
	std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback)
{
	publishTrunkPoses(feedback);
}

void Tiangong2ProInteractive::publishRightPoses(
	std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback)
{
	nlohmann::json msg_data;
	msg_data["ctrl_name"] = "wbmpc_simulation_ctrl";
	msg_data["right_arm"]["position"] = {
		feedback->pose.position.x,
		feedback->pose.position.y,
		feedback->pose.position.z
	};
	msg_data["right_arm"]["orientation"] = {
		feedback->pose.orientation.x,
		feedback->pose.orientation.y,
		feedback->pose.orientation.z,
		feedback->pose.orientation.w
	};

	auto msg = std_msgs::msg::String();
	msg.data = msg_data.dump();
	publisher_->publish(msg);
}

void Tiangong2ProInteractive::publishLeftPoses(
    std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback)
{
	nlohmann::json msg_data;
	msg_data["ctrl_name"] = "wbmpc_simulation_ctrl";
	msg_data["left_arm"]["position"] = {
		feedback->pose.position.x,
		feedback->pose.position.y,
		feedback->pose.position.z
	};
	msg_data["left_arm"]["orientation"] = {
		feedback->pose.orientation.x,
		feedback->pose.orientation.y,
		feedback->pose.orientation.z,
		feedback->pose.orientation.w
	};

	auto msg = std_msgs::msg::String();
	msg.data = msg_data.dump();
	publisher_->publish(msg);
}

void Tiangong2ProInteractive::publishBasePoses(
    std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback)
{
	nlohmann::json msg_data;
	msg_data["ctrl_name"] = "wbmpc_simulation_ctrl";
	msg_data["base_chassis"]["position"] = {
		feedback->pose.position.x,
		feedback->pose.position.y,
		feedback->pose.position.z
	};
	msg_data["base_chassis"]["orientation"] = {
		feedback->pose.orientation.x,
		feedback->pose.orientation.y,
		feedback->pose.orientation.z,
		feedback->pose.orientation.w
	};

	auto msg = std_msgs::msg::String();
	msg.data = msg_data.dump();
	publisher_->publish(msg);
}

void Tiangong2ProInteractive::publishTrunkPoses(
    std::shared_ptr<const visualization_msgs::msg::InteractiveMarkerFeedback> feedback)
{
	nlohmann::json msg_data;
	msg_data["ctrl_name"] = "wbmpc_simulation_ctrl";
	msg_data["trunk"]["position"] = {
		feedback->pose.position.x,
		feedback->pose.position.y,
		feedback->pose.position.z
	};
	msg_data["trunk"]["orientation"] = {
		feedback->pose.orientation.x,
		feedback->pose.orientation.y,
		feedback->pose.orientation.z,
		feedback->pose.orientation.w
	};

	auto msg = std_msgs::msg::String();
	msg.data = msg_data.dump();
	publisher_->publish(msg);
}
