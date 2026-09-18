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

#include "tiangong2pro_controller/task/TaskSchedule.h"
#include <pinocchio/multibody/model.hpp>
namespace ocs2 {
namespace mobile_manipulator {

ControlStrategy::ControlStrategy(std::vector<std::string> chain_lists, std::vector<ChainControlMode> initChainsMode,const PinocchioInterface& interface)
{
  chain_lists_ = chain_lists;
  for (const auto& chain_list : chain_lists) {
    bool name_state = false;
    for (const auto& chain_mode : initChainsMode) {
      if (chain_list == chain_mode.chain_name) {
        chainsMode_.insert(std::pair<std::string, ChainControlMode>(chain_list, chain_mode));
        name_state = true;
        break;
      }
    }
    if (!name_state)
      throw std::runtime_error(chain_list + " not found in chain lists");
  }
  assert(chainsMode_.size() == chain_lists_.size());
  // init chain configs
  chain_configs_ = getChainJointConfigurations(interface);
}


std::vector<ChainConfig> ControlStrategy::getChainJointConfigurations(
    const PinocchioInterface& interface) {
  const auto& model = interface.getModel();
  
  // 清除现有配置
  std::vector<ChainConfig> chainConfigs;

  // 处理每个chain
  for(const auto& chainDef : chainDefinitions_) {
    ChainConfig chainConfig;
    chainConfig.name = chainDef.name;
    chainConfig.index = chainDef.index;

    std::vector<int> stateIndices;
    // 获取所有关节的状态索引
    for(const auto& jointName : chainDef.jointNames) {
      if(model.existJointName(jointName)) {
        const int jointIndex = model.getJointId(jointName);
        const int stateIndex = model.idx_qs[jointIndex];
        const int nq = model.joints[jointIndex].nq();

        for(int i = 0; i < nq; ++i) {
          stateIndices.push_back(stateIndex + i);
        }
      }
      else if(!model.existFrame(jointName, pinocchio::FIXED_JOINT)) {
        std::cerr << "[getChainJointConfigurations] Warning: Joint " 
                  << jointName << " not found in model" << std::endl;
      }
    }

    if(!stateIndices.empty()) {
      std::sort(stateIndices.begin(), stateIndices.end());
      chainConfig.stateOffset = stateIndices.front();
      chainConfig.stateDim = stateIndices.size();
      chainConfigs.push_back(chainConfig);
    }
  }
  std::cout << "\n=== Chain Configurations ===\n";
  for (const auto& config : chainConfigs) {
    std::cout << "Chain: " << config.name
              << "\n  Index: " << config.index
              << "\n  State Offset: " << config.stateOffset
              << "\n  State Dimension: " << config.stateDim
              << "\n-------------------\n";
  }
  return chainConfigs;
}

}  // namespace mobile_manipulator
}  // namespace ocs2
