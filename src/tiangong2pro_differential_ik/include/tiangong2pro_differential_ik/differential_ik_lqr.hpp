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
};

struct LqrResult
{
  Eigen::VectorXd dq;
  Eigen::VectorXd task_velocity;
  double min_singular_value{0.0};
  bool saturated{false};
  double nullspace_speed{0.0};
};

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
      config.velocity_weight})
  {
    if (!std::isfinite(value) || value <= 0.0) {
      throw std::invalid_argument("LQR period and weights must be finite and positive");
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

inline void updateTaskVelocity(
  LqrResult & result, const Eigen::Ref<const Eigen::MatrixXd> & jacobian)
{
  result.task_velocity = jacobian * result.dq;
  if (!result.dq.allFinite() || !result.task_velocity.allFinite()) {
    throw std::runtime_error("Non-finite LQR output");
  }
}

inline LqrResult computeLqrStep(
  const Eigen::Ref<const Eigen::MatrixXd> & jacobian,
  const Eigen::Ref<const Eigen::VectorXd> & task_error,
  const LqrConfig & config, double dt,
  const Eigen::VectorXd & lower = {}, const Eigen::VectorXd & upper = {},
  const Eigen::VectorXd & posture_velocity = {})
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
    updateTaskVelocity(result, jacobian);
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
    updateTaskVelocity(result, jacobian);
  }
  // Reuse the diagnostic SVD of the original Jacobian, even after a bounded solve.
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(
    jacobian, posture_velocity.size() ? Eigen::ComputeFullV : 0);
  result.min_singular_value = svd.singularValues().minCoeff();
  if (posture_velocity.size()) {
    if (posture_velocity.size() != jacobian.cols() || !posture_velocity.allFinite())
    {
      throw std::invalid_argument("Invalid nullspace velocity");
    }
    const auto basis = svd.matrixV().rightCols(jacobian.cols() - svd.rank());
    const Eigen::VectorXd secondary = basis * (basis.transpose() * posture_velocity);
    // Scale the whole secondary step. Per-joint clipping would break J * secondary = 0.
    double scale = 1.0;
    if (bounded) {
      for (Eigen::Index i = 0; i < secondary.size(); ++i) {
        if (secondary[i] > 0.0) {
          scale = std::min(scale, (upper[i] - result.dq[i]) / secondary[i]);
        } else if (secondary[i] < 0.0) {
          scale = std::min(scale, (lower[i] - result.dq[i]) / secondary[i]);
        }
      }
    }
    const Eigen::VectorXd delta = std::max(0.0, scale) * secondary;
    if (!delta.allFinite()) {
      throw std::runtime_error("Non-finite nullspace step");
    }
    result.dq += delta;
    result.nullspace_speed = delta.norm();
    result.task_velocity = jacobian * result.dq;
  }
  return result;
}

}  // namespace differential_ik
}  // namespace tiangong2pro
