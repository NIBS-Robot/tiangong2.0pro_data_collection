#pragma once

#include <ocs2_oc/synchronized_module/ReferenceManager.h>
#include <ocs2_pinocchio_interface/PinocchioEndEffectorKinematicsCppAd.h>
#include <ocs2_pinocchio_interface/PinocchioEndEffectorKinematics.h>

namespace ocs2 {
class ExtendedReferenceManager : public ReferenceManager {
public:
    ExtendedReferenceManager(std::vector<TargetTrajectories> initialFramesTargetTrajectories = {TargetTrajectories()},
                             TargetTrajectories initialTargetTrajectories = TargetTrajectories(),
                             ModeSchedule initialModeSchedule = ModeSchedule())
        : ReferenceManager(initialFramesTargetTrajectories, initialTargetTrajectories, initialModeSchedule) {}

    ~ExtendedReferenceManager() override = default;


    inline void addEEKinematics(std::unique_ptr<EndEffectorKinematics<scalar_t>> eeKinematics) {
        // 打印eeKinematicsList_.size()
        // std::cout << "addEEKinematics endEffectorKinematicsPtrs_.size() = " << endEffectorKinematicsPtrs_.size() << std::endl;
        endEffectorKinematicsPtrs_.push_back(std::move(eeKinematics));
    }


    EndEffectorKinematics<scalar_t>* getEEKinematics(int index) {
        // 打印eeKinematicsList_.size()
        // std::cout << "getEEKinematics endEffectorKinematicsPtrs_.size() = " << endEffectorKinematicsPtrs_.size() << std::endl;

        if (index < 0 || index >= endEffectorKinematicsPtrs_.size()) {
            throw std::out_of_range("Index out of range");
        }
        return endEffectorKinematicsPtrs_[index].get();
    }

private:

    std::vector<std::unique_ptr<EndEffectorKinematics<scalar_t>>> endEffectorKinematicsPtrs_;
};
}  // namespace ocs2