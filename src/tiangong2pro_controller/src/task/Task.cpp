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

#include "tiangong2pro_controller/task/Task.h"

#include <ocs2_core/misc/Display.h>

#include <algorithm>
#include <cassert>
#include <cmath>

namespace ocs2 {
namespace mobile_manipulator {

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
bool isValidGait(const Task& task) {
  bool validGait = true;
  validGait &= task.duration > 0.0;
  validGait &= std::all_of(task.eventPhases.begin(), task.eventPhases.end(), [](scalar_t phase) { return 0.0 < phase && phase < 1.0; });
  validGait &= std::is_sorted(task.eventPhases.begin(), task.eventPhases.end());
  validGait &= task.eventPhases.size() + 1 == task.modeSequence.size();
  return validGait;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
bool isValidPhase(scalar_t phase) {
  return phase >= 0.0 && phase < 1.0;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
scalar_t wrapPhase(scalar_t phase) {
  phase = std::fmod(phase, 1.0);
  if (phase < 0.0) {
    phase += 1.0;
  }
  return phase;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
int getModeIndexFromPhase(scalar_t phase, const Task& task) {
  assert(isValidPhase(phase));
  assert(isValidGait(task));
  auto firstLargerValueIterator = std::upper_bound(task.eventPhases.begin(), task.eventPhases.end(), phase);
  return static_cast<int>(firstLargerValueIterator - task.eventPhases.begin());
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
size_t getModeFromPhase(scalar_t phase, const Task& task) {
  assert(isValidPhase(phase));
  assert(isValidGait(task));
  return task.modeSequence[getModeIndexFromPhase(phase, task)];
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
scalar_t timeLeftInGait(scalar_t phase, const Task& task) {
  assert(isValidPhase(phase));
  assert(isValidGait(task));
  return (1.0 - phase) * task.duration;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
scalar_t timeLeftInMode(scalar_t phase, const Task& task) {
  assert(isValidPhase(phase));
  assert(isValidGait(task));
  int modeIndex = getModeIndexFromPhase(phase, task);
  if (modeIndex < task.eventPhases.size()) {
    return (task.eventPhases[modeIndex] - phase) * task.duration;
  } else {
    return timeLeftInGait(phase, task);
  }
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::ostream& operator<<(std::ostream& stream, const Task& task) {
  stream << "Duration:       " << task.duration << "\n";
  stream << "Event phases:  {" << toDelimitedString(task.eventPhases) << "}\n";
  stream << "Mode sequence: {" << toDelimitedString(task.modeSequence) << "}\n";
  return stream;
}

}  // namespace mobile_manipulator
}  // namespace ocs2
