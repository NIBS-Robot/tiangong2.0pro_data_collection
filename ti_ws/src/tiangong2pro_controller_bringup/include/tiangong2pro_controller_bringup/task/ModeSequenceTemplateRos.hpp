/******************************************************************************
Copyright (c) 2021, Farbod Farshidian. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

 * Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
******************************************************************************/

#pragma once

#include "tiangong2pro_controller/nlohmann/json.hpp"
#include <tiangong2pro_controller/task/ModeSequenceTemplate.h>

#include <ocs2_msgs/msg/mode_schedule.hpp>
#include <vector>
#include <std_msgs/msg/string.hpp>


namespace ocs2 {
namespace mobile_manipulator {

/** Convert mode sequence template to ROS message */
inline std_msgs::msg::String createModeSequenceTemplateMsg(
    const ChainControlMode& ModeSequenceTemplate) {

	nlohmann::json msg_data;
  msg_data["chain_name"] = ModeSequenceTemplate.chain_name;
  msg_data["control_mode"] = ModeSequenceTemplate.control_mode;
  msg_data["follow_target"] = ModeSequenceTemplate.follow_target;
	auto msg = std_msgs::msg::String();
	msg.data = msg_data.dump();

  return msg;
}

/** Convert ROS message to mode sequence template */
inline ChainControlMode readModeSequenceTemplateMsg(
    const std_msgs::msg::String::SharedPtr msg) {
  std::vector<scalar_t> switchingTimes;
  std::vector<size_t> modeSequence;
  try
  {
    nlohmann::json data = nlohmann::json::parse(msg->data);
    if (data.contains("chain_name") && data.contains("control_mode"))
    {
      std::string chain_name = data["chain_name"].get<std::string>();
      ControlMode control_mode = data["control_mode"].get<ControlMode>();
      scalar_array_t follow_target = data["follow_target"].get<scalar_array_t>();
      std::cout << "chain_name: " << chain_name << ", control_mode: " << controlModeEnumToString(control_mode) << std::endl;

      return ChainControlMode(chain_name, control_mode, follow_target);
    }
  }
  catch (nlohmann::json::parse_error& e)
  {
    std::cout << "cv pose parse failed : " << e.what() << std::endl;
  }

}


// inline ocs2_msgs::msg::ModeSchedule createModeSequenceTemplateMsg(
//     const ModeSequenceTemplate& ModeSequenceTemplate) {
//   ocs2_msgs::msg::ModeSchedule modeScheduleMsg;
//   modeScheduleMsg.event_times.assign(
//       ModeSequenceTemplate.switchingTimes.begin(),
//       ModeSequenceTemplate.switchingTimes.end());
//   modeScheduleMsg.mode_sequence.assign(
//       ModeSequenceTemplate.modeSequence.begin(),
//       ModeSequenceTemplate.modeSequence.end());
//   return modeScheduleMsg;
// }


// /** Convert ROS message to mode sequence template */
// inline ModeSequenceTemplate readModeSequenceTemplateMsg(
//     const ocs2_msgs::msg::ModeSchedule& modeScheduleMsg) {
//   std::vector<scalar_t> switchingTimes(modeScheduleMsg.event_times.begin(),
//                                        modeScheduleMsg.event_times.end());
//   std::vector<size_t> modeSequence(modeScheduleMsg.mode_sequence.begin(),
//                                    modeScheduleMsg.mode_sequence.end());
//   return {switchingTimes, modeSequence};
// }

}  // namespace mobile_manipulator
}  // namespace ocs2
