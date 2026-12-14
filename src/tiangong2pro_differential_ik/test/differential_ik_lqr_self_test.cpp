#include "tiangong2pro_differential_ik/differential_ik_lqr.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace
{

void check(bool condition, const char * message)
{
  if (!condition) {
    std::cerr << "check failed: " << message << '\n';
    std::exit(EXIT_FAILURE);
  }
}

}  // namespace

int main()
{
  using tiangong2pro::differential_ik::LqrConfig;
  using tiangong2pro::differential_ik::computeLqrStep;

  LqrConfig config;
  constexpr double dt = 0.005;
  Eigen::MatrixXd jacobian = Eigen::MatrixXd::Identity(6, 7);
  Eigen::VectorXd error = Eigen::VectorXd::Constant(6, 0.005);
  const auto nominal = computeLqrStep(jacobian, error, config, dt);
  check(!nominal.saturated && nominal.dq[6] == 0.0, "redundant joint stays still");
  check(nominal.dq[0] > nominal.dq[3], "position cost increases feedback");
  for (int i = 0; i < 200; ++i) {
    error -= dt * jacobian * computeLqrStep(jacobian, error, config, dt).dq;
  }
  check(error.norm() < 0.0003, "closed loop converges");

  Eigen::MatrixXd redundant = jacobian;
  redundant.col(6) = redundant.col(0);
  error.setZero();
  error[0] = 0.01;
  Eigen::VectorXd lower = Eigen::VectorXd::Constant(7, -2.0);
  Eigen::VectorXd upper = -lower;
  upper[0] = 0.0;
  const auto free = computeLqrStep(redundant, error, config, dt);
  const auto limited = computeLqrStep(redundant, error, config, dt, lower, upper);
  check(limited.saturated && limited.dq[0] == 0.0 && limited.dq[6] > free.dq[6],
    "free joint compensates for upper limit");
  check(computeLqrStep(redundant, -error, config, dt, lower, upper).dq[0] < 0.0,
    "joint can move away from upper limit");
  lower[0] = -0.01;
  lower[6] = 0.0;
  const auto reverse = computeLqrStep(redundant, -error, config, dt, lower, upper);
  check(reverse.dq[0] == -0.01 && reverse.dq[6] == 0.0,
    "multiple lower bounds including a partial last step");
  const auto locked = computeLqrStep(
    redundant, error, config, dt, Eigen::VectorXd::Zero(7), Eigen::VectorXd::Zero(7));
  check(locked.dq.isZero() && locked.task_velocity.isZero(), "all joints blocked");

  Eigen::MatrixXd singular(6, 2);
  singular.setZero();
  singular(0, 0) = 1.0;
  singular(1, 1) = 1e-8;
  check(computeLqrStep(singular, error, config, dt).dq[1] < 1e-8, "weak mode is bounded");
  config.max_joint_speed = 0.2;
  error.setZero();
  error(0) = 1.0;
  error(1) = 1.0;

  const auto bounded = computeLqrStep(singular, error, config, dt);
  check(bounded.dq.allFinite(), "singular solution is finite");
  check(bounded.saturated, "singular solution reports saturation");
  check(bounded.dq.norm() <= config.max_joint_speed + 1e-12,
    "singular solution respects joint speed");

  config.max_linear_speed = 0.1;
  error.setZero();
  error.head<3>().setConstant(10.0);
  const auto limited_task = computeLqrStep(jacobian, error, config, dt);
  check(limited_task.task_velocity.head<3>().norm() <= 0.1 + 1e-12,
    "task velocity respects linear speed");

  error(0) = std::numeric_limits<double>::quiet_NaN();
  bool rejected_non_finite = false;
  try {
    computeLqrStep(jacobian, error, config, dt);
  } catch (const std::invalid_argument &) {
    rejected_non_finite = true;
  }
  check(rejected_non_finite, "non-finite input is rejected");

  return 0;
}
