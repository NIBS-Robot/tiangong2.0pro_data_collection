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

#include "tiangong2pro_controller/task/ModeSequenceTemplate.h"

#include <ocs2_core/misc/Display.h>
#include <ocs2_core/misc/LoadData.h>

namespace ocs2 {
namespace mobile_manipulator {

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::ostream& operator<<(std::ostream& stream, const ChainControlMode& chainControlMode)
{
  stream << "Template chain_name: {" << chainControlMode.chain_name << "}\n";
  return stream;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::vector<ChainControlMode> loadChainControlMode(const std::string& filename, const std::string& control_list, bool verbose)
{
  std::vector<std::string> chain_names;
  std::vector<ControlMode> control_mode;
  matrix_t follow_target;
  boost::property_tree::ptree pt;
  boost::property_tree::read_info(filename, pt);
  loadData::loadStdVector(filename, control_list + ".chain_names", chain_names, verbose);
  loadData::loadStdVector(filename, control_list + ".control_mode", control_mode, verbose);
  // loadData::loadEigenMatrix(filename, control_list + ".follow_target", follow_target);
  assert(control_mode.size() == chain_names.size());

  std::vector<ChainControlMode> chainControlModes;
  chainControlModes.reserve(chain_names.size());
  for (size_t i = 0; i < chain_names.size(); ++i) {
    chainControlModes.emplace_back(ChainControlMode(chain_names[i], control_mode[i], {}));
  }
  return chainControlModes;
}

}  // namespace mobile_manipulator
}  // namespace ocs2
