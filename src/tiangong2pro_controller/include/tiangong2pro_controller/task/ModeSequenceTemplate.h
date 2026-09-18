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

#include <iostream>
#include <vector>

#include <ocs2_core/reference/ModeSchedule.h>

#include "tiangong2pro_controller/task/Task.h"
#include "tiangong2pro_controller/task/MotionPhaseDefinition.h"

namespace ocs2 {
namespace mobile_manipulator {

enum ControlMode {
  MotionLess = 0,
  PassiveMotion = 1,
  QuickFollow = 2,
  SlowFollow = 3,
  FollowPoint = 4
};

inline std::istream& operator>>(std::istream& is, ControlMode& mode) {
    int value;
    is >> value;
    mode = static_cast<ControlMode>(value);
    return is;
}

static std::string controlModeEnumToString(ControlMode control_mode) {
  std::string controlModeTypeString;
  switch (control_mode) {
    case ControlMode::MotionLess:
      controlModeTypeString = "MotionLess";
      break;
    case ControlMode::PassiveMotion:
      controlModeTypeString = "PassiveMotion";
      break;
    case ControlMode::QuickFollow:
      controlModeTypeString = "QuickFollow";
      break;
    case ControlMode::SlowFollow:
      controlModeTypeString = "SlowFollow";
      break;
    case ControlMode::FollowPoint:
      controlModeTypeString = "FollowPoint";
      break;
    default:
      throw std::invalid_argument("Invalid manipulator model type provided.");
      break;
  }
  return controlModeTypeString;
}

inline std::ostream& operator<<(std::ostream& os, const ControlMode& controlMode) {
  os << controlModeEnumToString(controlMode);
  return os;
}

struct ChainControlMode {
  ChainControlMode()
    : chain_name("left_arm"), control_mode(ControlMode::MotionLess), follow_target({}) {}

  ChainControlMode(std::string chain_name_input, ControlMode control_mode_input, scalar_array_t follow_target_input)
    : chain_name(chain_name_input), control_mode(control_mode_input), follow_target(follow_target_input) {}

  std::string chain_name = "";
  ControlMode control_mode = ControlMode::MotionLess;
  scalar_array_t follow_target = {};
};

/** Swap two modesequence templates */
inline void swap(ChainControlMode& lh, ChainControlMode& rh) {
  std::swap(lh.chain_name, rh.chain_name);
  std::swap(lh.control_mode, rh.control_mode);
  lh.follow_target.swap(rh.follow_target);
}

/** Print the modesequence template */
std::ostream& operator<<(std::ostream& stream, const ChainControlMode& chainControlMode);

// ChainControlMode loadChainControlMode(const std::string& filename, const std::string& chainName, bool verbose = true);
std::vector<ChainControlMode> loadChainControlMode(const std::string& filename, const std::string& control_mode, bool verbose);




// /**
//  * ModeSequenceTemplate describes a periodic sequence of modes. It is defined by
//  * - switching times (size N+1), where the first time is 0, and the last time denotes the period of the cycle
//  * - modeSequence (size N), indicating the mode between the switching times.
//  */
// struct ModeSequenceTemplate {
//   /**
//    * Constructor for a ModeSequenceTemplate. The number of modes must be greater than zero (N > 0)
//    * @param [in] switchingTimesInput : switching times of size N + 1
//    * @param [in] modeSequenceInput : mode sequence of size N
//    */
//   ModeSequenceTemplate(std::vector<scalar_t> switchingTimesInput, std::vector<size_t> modeSequenceInput)
//       : switchingTimes(std::move(switchingTimesInput)), modeSequence(std::move(modeSequenceInput)) {
//     assert(!modeSequence.empty());
//     assert(switchingTimes.size() == modeSequence.size() + 1);
//   }
//   /**
//    * Defined as [t_0=0, t_1, .., t_n, t_(n+1)=T], where T is the overall duration
//    * of the template logic. t_1 to t_n are the event moments.
//    */
//   std::vector<scalar_t> switchingTimes;

//   /**
//    * Defined as [sys_0, sys_n], are the switching systems IDs. Here sys_i is
//    * active in period [t_i, t_(i+1)]
//    */
//   std::vector<size_t> modeSequence;
// };



// /** Swap two modesequence templates */
// inline void swap(ModeSequenceTemplate& lh, ModeSequenceTemplate& rh) {
//   lh.switchingTimes.swap(rh.switchingTimes);
//   lh.modeSequence.swap(rh.modeSequence);
// }

// /** Print the modesequence template */
// std::ostream& operator<<(std::ostream& stream, const ModeSequenceTemplate& modeSequenceTemplate);

// /** Converts a mode sequence template to a gait */
// Task toGait(const ModeSequenceTemplate& modeSequenceTemplate);

// /**
//  * Load a modesequence template from file.  The template needs to be declared as:
//  *
//  * topicName
//  * {
//  *   modeSequence
//  *   {
//  *     [0]     mode0
//  *     [1]     mode1
//  *   }
//  *   switchingTimes
//  *   {
//  *     [0]     0.0
//  *     [1]     t1
//  *     [2]     T
//  *   }
//  * }
//  */
// ModeSequenceTemplate loadModeSequenceTemplate(const std::string& filename, const std::string& topicName, bool verbose = true);

// /**
//  * Load a mode schedule template from file.  The schedule needs to be declared as:
//  *
//  * topicName
//  * {
//  *   modeSequence
//  *   {
//  *     [0]     mode0
//  *     [1]     mode1
//  *     [2]     mode2
//  *   }
//  *   eventTimes
//  *   {
//  *     [0]     t0
//  *     [1]     t1
//  *   }
//  * }
//  */
// ModeSchedule loadModeSchedule(const std::string& filename, const std::string& topicName, bool verbose);

}  // namespace mobile_manipulator
}  // namespace ocs2
