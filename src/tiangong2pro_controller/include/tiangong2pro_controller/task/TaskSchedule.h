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

#include <mutex>
#include <map>

#include <ocs2_core/misc/Lookup.h>
#include <ocs2_core/reference/ModeSchedule.h>

#include "tiangong2pro_controller/task/ModeSequenceTemplate.h"
#include <ocs2_pinocchio_interface/PinocchioInterface.h>
namespace ocs2 {
namespace mobile_manipulator {

class ControlStrategy {
 public:
  ControlStrategy(std::vector<std::string> chain_lists, std::vector<ChainControlMode> initChainsMode,const PinocchioInterface& interface);
  
  inline bool setChainControlMode(std::map<std::string, ChainControlMode> chainsMode) {
    for (const auto& mode : chainsMode_) {
        std::cout << "mode: " << mode.first << std::endl;
    }


    for (const auto& mode_pair : chainsMode) {
      // std::cout << "mode_pair: " << mode_pair.first << " " << controlModeEnumToString(mode_pair.second) << std::endl;
      auto iter = chainsMode_.find(mode_pair.first);
      if (iter != chainsMode_.end()) {
        iter->second = mode_pair.second;
      } else {
        std::cerr << "Error: can't find chain_name " << mode_pair.first << " in chainsMode_\n";
        return false;
      }
    }
    return true;
  }
  
  inline ChainControlMode getChainControlMode(const std::string& chain_name) const {
    auto iter = chainsMode_.find(chain_name);
    if (iter != chainsMode_.end()) {
      return iter->second;
    }
    return ChainControlMode(chain_name, ControlMode::MotionLess, {});
  }
  std::vector<ChainConfig> getChainConfigs() const {
    return chain_configs_;
  }
 private:

  struct ChainDefinition {
    std::string name;
    std::vector<std::string> jointNames;
    int index;
  };
    // 定义所有chain的配置
  const std::vector<ChainDefinition> chainDefinitions_ = {
    {
      .name = "left_tcp_link",
      .jointNames = {"shoulder_pitch_l_joint", "shoulder_roll_l_joint", "shoulder_yaw_l_joint", 
                    "elbow_pitch_l_joint", "elbow_yaw_l_joint", "wrist_pitch_l_joint", "wrist_roll_l_joint"},
      .index = 1
    },
    {
      .name = "right_tcp_link",
      .jointNames = {"shoulder_pitch_r_joint", "shoulder_roll_r_joint", "shoulder_yaw_r_joint", 
                    "elbow_pitch_r_joint", "elbow_yaw_r_joint", "wrist_pitch_r_joint", "wrist_roll_r_joint"},
      .index = 0
    }
    // ,
    // {
    //   .name = "trunk_4_link",
    //   .jointNames = {"trunk_1_joint", "trunk_2_joint", "trunk_3_joint"},
    //   .index = 2
    // },
    // {
    //   .name = "base_link",
    //   .jointNames = {"root_joint"},
    //   .index = 3
    // }
  };

  std::vector<ChainConfig> getChainJointConfigurations(const PinocchioInterface& interface);
  std::vector<std::string> chain_lists_;
  std::map<std::string, ChainControlMode> chainsMode_ = {};
  std::vector<ChainConfig> chain_configs_;
  // std::vector<ChainControlMode> chainsMode_ = {};
};

// class TaskSchedule {
//  public:
//   // TaskSchedule(ModeSchedule initModeSchedule, ModeSequenceTemplate initModeSequenceTemplate, scalar_t phaseTransitionStanceTime);
//   TaskSchedule(ModeSchedule initModeSchedule, ModeSequenceTemplate initModeSequenceTemplate, scalar_t phaseTransitionStanceTime);
//   // TaskSchedule(ChainControlMode initChainMode)

//   /**
//    * Sets the mode schedule.
//    *
//    * @param [in] modeSchedule: The mode schedule to be used.
//    */
//   void setModeSchedule(const ModeSchedule& modeSchedule) { modeSchedule_ = modeSchedule; }
//   // void setModeSchedule(const ChainControlMode& controlMode) { currentChainControlMode_ = controlMode; }

//   /**
//    * Gets the mode schedule.
//    *
//    * @param [in] lowerBoundTime: The smallest time for which the ModeSchedule should be defined.
//    * @param [in] upperBoundTime: The greatest time for which the ModeSchedule should be defined.
//    */
//   ModeSchedule getModeSchedule(scalar_t lowerBoundTime, scalar_t upperBoundTime);

//   /**
//    * Used to insert a new user defined logic in the given time period.
//    *
//    * @param [in] startTime: The initial time from which the new mode sequence template should start.
//    * @param [in] finalTime: The final time until when the new mode sequence needs to be defined.
//    */
//   void insertModeSequenceTemplate(const ModeSequenceTemplate& modeSequenceTemplate, scalar_t startTime, scalar_t finalTime);

//  private:
//   /**
//    * Extends the switch information from lowerBoundTime to upperBoundTime based on the template mode sequence.
//    *
//    * @param [in] startTime: The initial time from which the mode schedule should be appended with the template.
//    * @param [in] finalTime: The final time to which the mode schedule should be appended with the template.
//    */
//   void tileModeSequenceTemplate(scalar_t startTime, scalar_t finalTime);

//  private:
//   // ChainControlMode currentChainControlMode_;
//   ModeSchedule modeSchedule_;
//   ModeSequenceTemplate modeSequenceTemplate_;
//   scalar_t phaseTransitionStanceTime_;
// };

}  // namespace mobile_manipulator
}  // namespace ocs2
