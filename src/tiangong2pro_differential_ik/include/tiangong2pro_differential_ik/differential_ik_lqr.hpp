#pragma once

#include <Eigen/Core>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tiangong2pro
{
namespace differential_ik
{

struct LqrConfig
{
  double position_weight{400.0};
  double orientation_weight{16.0};
  double velocity_weight{1.0};
  double max_linear_speed{0.25};
  double max_angular_speed{0.75};
  double max_joint_speed{2.0};
};

struct LqrResult
{
  Eigen::VectorXd dq;
  Eigen::VectorXd task_velocity;
  double min_singular_value{0.0};
  bool saturated{false};
};

template<typename Derived>
inline double normLimitScale(const Eigen::MatrixBase<Derived> & vector, double max_norm)
{
  const double norm = vector.norm();
  return norm > max_norm ? max_norm / norm : 1.0;
}

inline Eigen::VectorXd lqrVelocity(
  const Eigen::Ref<const Eigen::MatrixXd> & jacobian,
  const Eigen::Ref<const Eigen::VectorXd> & task_error,
  const LqrConfig & config, double dt)
{
  if (jacobian.rows() != task_error.size() || jacobian.rows() != 6 || jacobian.cols() == 0) {
    throw std::invalid_argument("LQR expects a 6xN Jacobian and a 6D task error");
  }
  if (!jacobian.allFinite() || !task_error.allFinite()) {
    throw std::invalid_argument("LQR inputs must be finite");
  }
  for (double value : {dt, config.position_weight, config.orientation_weight,
      config.velocity_weight, config.max_linear_speed, config.max_angular_speed,
      config.max_joint_speed})
  {
    if (!std::isfinite(value) || value <= 0.0) {
      throw std::invalid_argument("LQR period, weights and limits must be finite and positive");
    }
  }

  // e_next = e - dt J dq. Whiten the task cost so each SVD mode has unit state cost.
  Eigen::VectorXd weights(6);
  weights.head<3>().setConstant(std::sqrt(config.position_weight));
  weights.tail<3>().setConstant(std::sqrt(config.orientation_weight));
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(
    weights.asDiagonal() * jacobian, Eigen::ComputeThinU | Eigen::ComputeThinV);
  Eigen::VectorXd modes = svd.matrixU().transpose() * (weights.asDiagonal() * task_error);
  for (Eigen::Index i = 0; i < modes.size(); ++i) {
    const double b = dt * svd.singularValues()[i];
    // 100-step Riccati recursion with terminal cost Q and locally constant J.
    double cost = 1.0;
    double gain = 0.0;
    for (int step = 0; step < 100; ++step) {
      const double denominator = config.velocity_weight + b * b * cost;
      gain = b * cost / denominator;
      cost = 1.0 + cost * config.velocity_weight / denominator;
    }
    modes[i] *= gain;
  }

  return svd.matrixV() * modes;
}

inline void limitSpeeds(
  LqrResult & result, const Eigen::Ref<const Eigen::MatrixXd> & jacobian,
  const LqrConfig & config)
{
  result.task_velocity = jacobian * result.dq;
  if (!result.dq.allFinite() || !result.task_velocity.allFinite()) {
    throw std::runtime_error("Non-finite LQR output");
  }
  const double scale = std::min({
    normLimitScale(result.task_velocity.head<3>(), config.max_linear_speed),
    normLimitScale(result.task_velocity.tail<3>(), config.max_angular_speed),
    normLimitScale(result.dq, config.max_joint_speed)});
  result.dq *= scale;
  result.task_velocity *= scale;
  result.saturated = result.saturated || scale < 1.0;
}

inline LqrResult computeLqrStep(
  const Eigen::Ref<const Eigen::MatrixXd> & jacobian,
  const Eigen::Ref<const Eigen::VectorXd> & task_error,
  const LqrConfig & config, double dt,
  const Eigen::VectorXd & lower = {}, const Eigen::VectorXd & upper = {})
{
  const bool bounded = lower.size() || upper.size();
  if (bounded && (lower.size() != jacobian.cols() || upper.size() != jacobian.cols() ||
    !lower.allFinite() || !upper.allFinite() || (lower.array() > 0).any() ||
    (upper.array() < 0).any()))
  {
    throw std::invalid_argument("Joint velocity intervals must be finite and contain zero");
  }

  LqrResult result;
  Eigen::VectorXd clipped;
  Eigen::MatrixXd free_jacobian = jacobian;
  Eigen::VectorXd residual = task_error;
  Eigen::VectorXd fixed = Eigen::VectorXd::Zero(jacobian.cols());
  for (Eigen::Index pass = 0; pass <= jacobian.cols(); ++pass) {
    result.dq = lqrVelocity(free_jacobian, residual, config, dt);
    for (Eigen::Index i = 0; i < jacobian.cols(); ++i) {
      if (free_jacobian.col(i).isZero(0.0)) {
        result.dq[i] = fixed[i];
      }
    }
    limitSpeeds(result, jacobian, config);
    if (!bounded) {
      break;
    }

    // Fix the largest violation, then solve the remaining task with the free joints.
    Eigen::Index index;
    const double violation = (lower - result.dq).cwiseMax(result.dq - upper).maxCoeff(&index);
    if (violation <= 0.0) {
      break;
    }
    if (pass == 0) {
      clipped = result.dq.cwiseMax(lower).cwiseMin(upper);
    }
    fixed[index] = std::clamp(result.dq[index], lower[index], upper[index]);
    residual -= dt * fixed[index] * jacobian.col(index);
    free_jacobian.col(index).setZero();
    result.saturated = true;
  }
  if (clipped.size()) {
    // Half compensation damps abrupt changes when the set of free joints changes.
    result.dq = 0.5 * (clipped + result.dq);
    limitSpeeds(result, jacobian, config);
  }
  result.min_singular_value = Eigen::JacobiSVD<Eigen::MatrixXd>(jacobian).singularValues().minCoeff();
  return result;
}

}  // namespace differential_ik
}  // namespace tiangong2pro
