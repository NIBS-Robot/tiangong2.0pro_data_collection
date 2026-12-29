#pragma once

#include <Eigen/Geometry>
#include <optional>
#include <vector>

namespace tiangong2pro::analytical_ik
{
enum class Side { Left, Right };
using Joints = Eigen::Matrix<double, 7, 1>;

struct Pose
{
  Eigen::Vector3d position;
  Eigen::Matrix3d rotation;
};

struct State
{
  Pose tcp;
  Eigen::Vector3d elbow;
  Eigen::Vector3d wrist;
  std::optional<double> arm_angle;  // Undefined for a collinear shoulder, elbow and wrist.
};

enum class Status { Success, InvalidInput, Unreachable, UndefinedArmAngle, NoFeasibleBranch, StepExceeded };
struct Result
{
  Status status;
  std::vector<Joints> solutions;
};

// Each sign identifies an Euler/elbow branch. Zero denotes a merged branch.
struct Configuration
{
  int shoulder;
  int elbow;
  int wrist;
};

bool compatibleConfiguration(const Configuration & current, const Configuration & candidate);

class BranchHysteresis
{
public:
  explicit BranchHysteresis(int required_cycles = 1);

  bool accepts(const Configuration & current, const Configuration & candidate);
  void reset();

private:
  int required_cycles_;
  int pending_cycles_{0};
  std::optional<Configuration> pending_;
};

struct ArmAngleInterval
{
  double lower, upper;  // Radians, split at the -pi/+pi seam.
  bool include_lower, include_upper;
  bool contains(double angle) const;
};

struct BranchIntervals
{
  Configuration configuration;
  std::vector<ArmAngleInterval> intervals;
};

struct FeasibleArmAngles
{
  Status status;
  std::vector<BranchIntervals> branches;
  std::vector<ArmAngleInterval> intervals;  // Union across all configurations.
};

FeasibleArmAngles feasibleArmAngles(Side side, const Pose & tcp);

struct Selection
{
  Status status;
  std::optional<Joints> joints;
  // Only valid on success.
  Configuration configuration{};
};

Configuration configuration(const Joints & q);
// previous is the measured or last accepted position. max_step is in radians per joint.
Selection inverseContinuous(Side side, const Pose & tcp, double arm_angle,
  const Joints & previous, double max_step);

struct AngleWeights
{
  double motion{1.0};
  double arm_angle{0.1};
  double limits{0.01};
  double singularity{0.01};
  double posture{0.002};
  double branch_change{0.1};
};

struct OptimalSelection
{
  Status status;
  std::optional<Joints> joints;
  // Valid only on success. Angle is in [-pi, pi].
  Configuration configuration{};
  double arm_angle{};
  double cost{};
};

// Search across all feasible arm angles, subject to the per-joint step bound.
OptimalSelection inverseOptimal(Side side, const Pose & tcp, const Joints & previous,
  double max_step, const AngleWeights & weights = {});

// Metres and radians in waist_yaw_link. Spherical wrist approximation, not hardware FK.
State forward(Side side, const Joints & q);
Result inverse(Side side, const Pose & tcp, double arm_angle);
}  // namespace tiangong2pro::analytical_ik
