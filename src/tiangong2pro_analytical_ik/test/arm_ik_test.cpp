#include "tiangong2pro_analytical_ik/arm_ik.hpp"
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/parsers/urdf.hpp>

#include <array>
#include <chrono>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace tiangong2pro::analytical_ik;

void check(bool ok, const char * reason)
{
  if (!ok) {
    throw std::runtime_error(reason);
  }
}

bool contains(const std::vector<ArmAngleInterval> & intervals, double angle)
{
  for (const auto & interval : intervals) {
    if (interval.contains(angle)) {
      return true;
    }
  }
  return false;
}

void compare(Side side, const Pose & pose, const FeasibleArmAngles & domain, double angle)
{
  const auto fixed = inverse(side, pose, angle);
  check(contains(domain.intervals, angle) == !fixed.solutions.empty(), "union mismatch");
  std::size_t matches = 0;
  for (const auto & branch : domain.branches) {
    const auto gc = branch.configuration;
    bool found = false;
    for (const auto & q : fixed.solutions) {
      const auto c = configuration(q);
      found |= c.shoulder == gc.shoulder && c.elbow == gc.elbow && c.wrist == gc.wrist;
    }
    check(contains(branch.intervals, angle) == found, "branch mismatch");
    matches += found;
  }
  check(matches == fixed.solutions.size(), "missing configuration");
}

void verifyDomain(Side side, const State & state, int steps)
{
  constexpr double pi = 3.14159265358979323846;
  const auto domain = feasibleArmAngles(side, state.tcp);
  check(domain.status == Status::Success && !domain.branches.empty(), "missing feasible domain");
  compare(side, state.tcp, domain, *state.arm_angle);
  for (const auto & branch : domain.branches) {
    double last = -pi;
    for (const auto & range : branch.intervals) {
      check(last <= range.lower && range.lower <= range.upper && range.upper <= pi, "range order");
      last = range.upper;
      for (double angle : {range.lower, range.upper}) {
        compare(side, state.tcp, domain, angle);
        compare(side, state.tcp, domain, angle - 1e-6);
        compare(side, state.tcp, domain, angle + 1e-6);
      }
    }
  }
  for (int i = 0; i <= steps; ++i) {
    compare(side, state.tcp, domain, -pi + (2*pi*i)/steps);
  }
}

// Independent dense-search reference using the URDF bounds and default weights.
double referenceCost(Side side, const Joints & seed, const Joints & q, double delta,
  const Joints & lo, const Joints & hi)
{
  const double pi = std::acos(-1.0);
  const double band = pi / 18;
  const Joints margins = (q - lo).cwiseMin(hi - q);
  const double limit_cost = (1 - margins.array() / band).max(0).square().sum();
  Eigen::Vector3d factors(std::cos(q[1]), std::sin(q[3] + std::atan2(0.02172, 0.145)),
    std::cos(q[5]));
  const double singular_cost =
    (1 - factors.array().abs() / std::sin(band)).max(0).square().sum();
  Joints posture = q;
  posture[1] -= side == Side::Left ? 0.17 : -0.17;
  posture[3] += pi/3;
  const double bias = 0.25 * posture.squaredNorm() +
    0.75 * (posture[1]*posture[1] + posture[3]*posture[3]);
  const auto a = configuration(seed), b = configuration(q);
  const bool changed = a.shoulder*b.shoulder < 0 || a.elbow*b.elbow < 0 || a.wrist*b.wrist < 0;
  return (q - seed).squaredNorm() + 0.1*delta*delta + 0.01*(limit_cost + singular_cost) +
    0.002*bias + 0.1*changed;
}

void verifyOptimal(Side side, const Joints & seed, const Pose & target, double step)
{
  const auto selected = inverseOptimal(side, target, seed, step);
  check(selected.status == Status::Success && selected.joints && std::isfinite(selected.cost),
    "no automatic solution");
  const auto & q = *selected.joints;
  check((q - seed).cwiseAbs().maxCoeff() <= step, "automatic step limit");
  const auto fk = forward(side, q);
  check((fk.tcp.position - target.position).norm() < 1e-8 &&
    (fk.tcp.rotation - target.rotation).norm() < 1e-8, "automatic FK");
  check(std::abs(std::remainder(*fk.arm_angle - selected.arm_angle, 2*std::acos(-1.0))) < 1e-7,
    "automatic angle");
  check(contains(feasibleArmAngles(side, target).intervals, selected.arm_angle), "outside domain");
}

void testTracking(Side side)
{
  constexpr double pi = 3.14159265358979323846;
  Joints q = Joints::Zero();
  q[3] = -pi/3;
  Joints previous = q;
  double worst = 0;
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < 1200; ++i) {
    const double t = 2*pi*i/600;
    q[0] = 0.25 * std::sin(t);
    q[1] = (side == Side::Left ? 1 : -1) * 0.15 * (1 - std::cos(t));
    q[3] = -pi/3 + 0.2 * std::sin(2*t);
    q[6] = 0.22 * std::sin(t);
    const auto goal = forward(side, q);
    const auto result = inverseOptimal(side, goal.tcp, previous, 0.015);
    check(result.status == Status::Success && result.joints, "tracking dropped");
    const auto state = forward(side, *result.joints);
    check((state.tcp.position - goal.tcp.position).norm() < 1e-8 &&
      (state.tcp.rotation - goal.tcp.rotation).norm() < 1e-8, "trajectory residual");
    worst = std::max(worst, (*result.joints - previous).cwiseAbs().maxCoeff());
    previous = *result.joints;
  }
  check(worst <= 0.015, "trajectory step");
  std::cout << "1200 frames, max step rad=" << worst << " mean us=" <<
    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count()/1200
    << std::endl;
  const auto target = forward(side, q).tcp;
  check(inverseOptimal(side, target, Joints::Zero(), 0.001).status == Status::StepExceeded,
    "infeasible step");
  AngleWeights bad;
  bad.limits = -1;
  check(inverseOptimal(side, target, q, 0.01, bad).status == Status::InvalidInput, "bad weight");
  check(inverseOptimal(side, target, q, 0).status == Status::InvalidInput, "zero step");
  AngleWeights motion_only{1, 0, 0, 0, 0, 0};
  const auto still = inverseOptimal(side, target, q, 0.01, motion_only);
  check(still.joints && still.cost < 1e-18, "motion-only selection should hold");
}

int main(int argc, char ** argv)
{
  check(argc == 2, "Expected URDF path");
  pinocchio::Model model;
  pinocchio::urdf::buildModel(argv[1], model);
  pinocchio::Data data(model);
  Eigen::VectorXd full = pinocchio::neutral(model);
  const auto waist = model.getFrameId("waist_yaw_link");
  std::mt19937 rng(20251215);
  constexpr double pi = 3.14159265358979323846;

  const Configuration branch_a{1, 1, 1};
  const Configuration branch_b{-1, 1, 1};
  const Configuration merged{0, 1, 1};
  check(compatibleConfiguration(branch_a, merged), "merged branch is compatible");
  check(!compatibleConfiguration(branch_a, branch_b), "opposite branch is not compatible");
  BranchHysteresis hysteresis(3);
  check(!hysteresis.accepts(branch_a, branch_b), "first branch switch cycle deferred");
  check(!hysteresis.accepts(branch_a, branch_b), "second branch switch cycle deferred");
  check(hysteresis.accepts(branch_a, branch_b), "confirmed branch switch accepted");
  hysteresis.reset();
  check(!hysteresis.accepts(branch_a, branch_b), "pending switch restarted");
  check(hysteresis.accepts(branch_a, branch_a), "same branch clears pending switch");
  check(!hysteresis.accepts(branch_a, branch_b), "pending switch restarts after same branch");
  check(hysteresis.accepts(branch_a, merged), "merged branch switches immediately");

  for (Side side : {Side::Left, Side::Right}) {
    const bool left = side == Side::Left;
    const std::string suffix = left ? "_l" : "_r";
    const auto tcp = model.getFrameId(left ? "left_tcp_link" : "right_tcp_link");
    const auto elbow = model.getFrameId("elbow_pitch" + suffix + "_link");
    const auto wrist = model.getFrameId("wrist_pitch" + suffix + "_link");
    const std::array<std::string, 7> names = {"shoulder_pitch", "shoulder_roll", "shoulder_yaw",
      "elbow_pitch", "elbow_yaw", "wrist_pitch", "wrist_roll"};
    Joints lo, hi;
    std::array<int, 7> idx;
    for (int i = 0; i < 7; ++i) {
      const auto id = model.getJointId(names[i] + suffix + "_joint");
      idx[i] = model.joints.at(id).idx_q();
      lo[i] = model.lowerPositionLimit[idx[i]];
      hi[i] = model.upperPositionLimit[idx[i]];
    }
    double max_position = 0, max_rotation = 0, max_real = 0, micros = 0;
    int multiple = 0;
    for (int sample = 0; sample < 10000; ++sample) {
      Joints q;
      for (int i = 0; i < 7; ++i) {
        q[i] = std::uniform_real_distribution<double>(lo[i], hi[i])(rng);
        full[idx[i]] = q[i];
      }
      pinocchio::framesForwardKinematics(model, data, full);
      const auto base = data.oMf.at(waist).inverse();
      const auto actual = base * data.oMf.at(tcp);
      const auto w = base * data.oMf.at(wrist);
      const auto e = base * data.oMf.at(elbow);
      const Pose target{w.translation() - 0.1048 * actual.rotation().col(2), actual.rotation()};
      const auto fk = forward(side, q);
      check((fk.elbow - e.translation()).norm() < 1e-10 &&
        (fk.wrist - w.translation()).norm() < 1e-10 &&
        (fk.tcp.position - target.position).norm() < 1e-10 &&
        (fk.tcp.rotation - target.rotation).norm() < 1e-10, "URDF geometry mismatch");
      const double offset = (actual.translation() - target.position).norm();
      check(std::abs(offset - 0.04 * std::abs(std::sin(q[6] / 2))) < 1e-10, "wrist offset");
      max_real = std::max(max_real, offset);
      const double angle = fk.arm_angle.value();
      if (sample < 100) {
        verifyDomain(side, fk, 3600);
        verifyOptimal(side, q, target, 1e-5);
        Joints seed = q * 0.8;
        verifyOptimal(side, seed, target, 0.7);
        const double prior_angle = forward(side, seed).arm_angle.value();
        const auto automatic = inverseOptimal(side, target, seed, 0.7);
        check(std::abs(referenceCost(side, seed, *automatic.joints,
          std::remainder(automatic.arm_angle - prior_angle, 2*pi), lo, hi) - automatic.cost) < 1e-10,
          "default cost mismatch");
        const AngleWeights motion_only{1, 0, 0, 0, 0, 0};
        const auto optimum = inverseOptimal(side, target, seed, 0.7, motion_only);
        check(optimum.joints.has_value(), "motion-only optimizer");
        for (int k = -1800; k <= 1800; ++k) {
          for (const auto & alternative : inverse(side, target, pi*k/1800).solutions) {
            if ((alternative - seed).cwiseAbs().maxCoeff() <= 0.7) {
              const double delta = std::remainder(pi*k/1800 - prior_angle, 2*pi);
              check(automatic.cost <= referenceCost(side, seed, alternative, delta, lo, hi) + 1e-7,
                "default cost worse than dense grid");
              check(optimum.cost <= (alternative - seed).squaredNorm() + 1e-7,
                "worse than 0.1 degree grid");
            }
          }
        }
      }
      const auto start = std::chrono::steady_clock::now();
      const auto result = inverse(side, target, angle);
      micros += std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - start).count();
      bool recovered = false;
      multiple += result.solutions.size() > 1;
      for (const auto & candidate : result.solutions) {
        check((candidate - lo).minCoeff() >= -1e-12 &&
          (hi - candidate).minCoeff() >= -1e-12, "joint limit");
        recovered |= (candidate - q).norm() < 1e-7;
        const auto state = forward(side, candidate);
        check(std::abs(std::remainder(state.arm_angle.value() - angle, 2*pi)) < 1e-7,
          "changed arm angle");
        for (int i = 0; i < 7; ++i) {
          full[idx[i]] = candidate[i];
        }
        pinocchio::framesForwardKinematics(model, data, full);
        const auto t = base * data.oMf[tcp];
        const auto center = base * data.oMf[wrist];
        max_position = std::max(max_position,
          (center.translation() - 0.1048 * t.rotation().col(2) - target.position).norm());
        max_rotation = std::max(max_rotation,
          Eigen::AngleAxisd(t.rotation().transpose() * target.rotation).angle());
      }
      check(recovered, "original configuration missing");
      const auto selected = inverseContinuous(side, target, angle, q, 1e-6);
      check(selected.status == Status::Success && (*selected.joints - q).norm() < 1e-7,
        "failed to retain seeded solution");
      check(selected.configuration.wrist == 1, "wrist limits exclude alternate ZYX branch");
    }
    check(max_position < 1e-8 && max_rotation < 1e-8 && multiple > 0, "round-trip or branches");
    std::cout << suffix << " 10000 recovered, multiple=" << multiple << " max m=" << max_position
              << " max rad=" << max_rotation << " real wrist error m=" << max_real
              << " mean us=" << micros / 10000 << std::endl;

    for (Joints q : {lo, hi, Joints(Joints::Zero())}) {
      const auto s = forward(side, q);
      verifyDomain(side, s, 3600);
      check(inverse(side, s.tcp, *s.arm_angle + 2*pi).status == Status::Success, "limits/wrap");
    }
    if (left) {
      for (double margin : {0.0, 1e-5}) {
        const auto corner = forward(side, lo.array() + margin);
        const auto feasible = feasibleArmAngles(side, corner.tcp);
        bool found = false;
        for (const auto & interval : feasible.intervals) {
          if (interval.contains(*corner.arm_angle)) {
            const double width = interval.upper - interval.lower;
            found = margin == 0 ? width == 0 : (width > 0 && width < pi/1800);
          }
        }
        check(found, "preserve singleton and sub-grid intervals at combined limits");
      }
    }
    // Cancel the shoulder mount roll so SW is vertical at zero elbow pitch.
    Joints vertical = Joints::Zero();
    vertical[1] = left ? -0.087266 : 0.087266;
    const auto pole = forward(side, vertical);
    check(std::abs(pole.arm_angle.value()) < 1e-10 &&
      inverse(side, pole.tcp, 0).status == Status::Success, "vertical SW reference");
    // Elbow bends beyond the near-straight region, so the opposite bend violates J4.
    // A required 80-degree wrist pitch then excludes the remaining branch.
    Joints outside = Joints::Zero();
    outside[3] = -160*pi/180;
    const auto blocked = feasibleArmAngles(side, forward(side, outside).tcp);
    check(blocked.status == Status::NoFeasibleBranch && blocked.intervals.empty(),
      "both elbow branches outside limits");
    outside[3] = -pi/3;
    outside[5] = 80*pi/180;
    const auto excluded = forward(side, outside);
    check(inverse(side, excluded.tcp, *excluded.arm_angle).status == Status::NoFeasibleBranch,
      "reject unreachable wrist pitch");
    Joints q = Joints::Zero();
    q[1] = left ? pi/2 : -pi/2;
    q[0] = 0.6;
    q[2] = -0.4;
    q[3] = -pi/3;
    const auto lock = forward(side, q);
    check(inverse(side, lock.tcp, *lock.arm_angle).status == Status::Success, "shoulder lock");
    const double mirror = left ? 1 : -1;
    testTracking(side);
    verifyOptimal(side, q, lock.tcp, 0.001);
    verifyDomain(side, lock, 3600);
    verifyDomain(side, pole, 3600);
    const auto hold = inverseContinuous(side, lock.tcp, *lock.arm_angle, q, 0.01);
    check(hold.joints && (*hold.joints - q).norm() < 1e-9, "shoulder lock continuity");
    Joints previous = q;
    previous[0] = 2.7;
    previous[2] = -mirror * 2.5;
    previous[1] = mirror * (pi/2 - 0.101);
    for (int i = -100; i <= 100; ++i) {
      Joints next = previous;
      next[1] = mirror * (pi/2 + i * 0.001);
      const auto s = forward(side, next);
      const auto step = inverseContinuous(side, s.tcp, s.arm_angle.value(), previous, 0.002);
      check(step.joints && (*step.joints - next).norm() < 1e-8, "cross shoulder lock");
      check(step.configuration.shoulder == ((i < 0) - (i > 0)), "shoulder branch");
      previous = *step.joints;
    }

    Joints path(-1.2, mirror * 0.3, -2.8, -1.1, 0.2, 0.1, 0.3);
    previous = path;
    double last_angle = forward(side, path).arm_angle.value();
    int wraps = 0;
    for (int i = 1; i <= 1120; ++i) {
      path[2] = -2.8 + 0.005 * i;
      const auto s = forward(side, path);
      const double angle = s.arm_angle.value();
      wraps += std::abs(angle - last_angle) > pi;
      last_angle = angle;
      const auto step = inverseContinuous(side, s.tcp, angle, previous, 0.006);
      check(step.joints && (*step.joints - path).norm() < 1e-8, "arm angle wrap continuity");
      previous = *step.joints;
    }
    std::cout << "arm angle wraps=" << wraps << std::endl;
    check(wraps > 0, "trajectory must exercise the arm angle cut");
    path[0] = 2.95;
    const auto far = forward(side, path);
    previous = path;
    previous[0] = -2.95;
    const auto jump = inverseContinuous(side, far.tcp, *far.arm_angle, previous, 0.5);
    check(!jump.joints && jump.status == Status::StepExceeded, "bounded joint wrap rejected");
    check(inverseContinuous(side, far.tcp, *far.arm_angle, path, NAN).status ==
      Status::InvalidInput, "invalid step");
    previous[0] = 2*pi;
    check(inverseContinuous(side, far.tcp, *far.arm_angle, previous, 0.1).status ==
      Status::InvalidInput, "invalid seed");
    q[3] = -std::atan2(0.02172, 0.145);
    check(configuration(q).elbow == 0, "geometric elbow boundary");
    Joints bent = q;
    bent[3] += 0.01;
    check(configuration(bent).elbow == 1, "positive geometric bend");
    bent[3] -= 0.02;
    check(configuration(bent).elbow == -1, "negative geometric bend");
    // Cross the elbow branch boundary without sampling the undefined collinear point.
    const auto negative = forward(side, bent);
    previous = bent;
    previous[3] += 0.02;
    const auto switched = inverseContinuous(side, negative.tcp, *negative.arm_angle, previous, 0.025);
    check(switched.joints && (*switched.joints - bent).norm() < 1e-8 &&
      switched.configuration.elbow == -1, "allow a nearby alternate elbow branch");
    const auto straight = forward(side, q);
    check(inverseContinuous(side, straight.tcp, 0, previous, 0.025).status ==
      Status::UndefinedArmAngle, "propagate singularity");
    check(feasibleArmAngles(side, straight.tcp).status == Status::UndefinedArmAngle,
      "undefined domain at extension");
    check(inverseOptimal(side, straight.tcp, q, 0.1).status == Status::UndefinedArmAngle,
      "automatic singularity");
    check(!straight.arm_angle &&
      inverse(side, straight.tcp, 0).status == Status::UndefinedArmAngle, "straight elbow");
    Pose invalid = straight.tcp;
    invalid.position.x() += 5;
    check(inverse(side, invalid, 0).status == Status::Unreachable, "unreachable");
    check(feasibleArmAngles(side, invalid).status == Status::Unreachable, "unreachable domain");
    invalid.rotation.col(0) *= -1;
    check(feasibleArmAngles(side, invalid).status == Status::InvalidInput, "invalid domain");
    check(inverse(side, invalid, 0).status == Status::InvalidInput, "reflection");
    check(inverse(side, lock.tcp, NAN).status == Status::InvalidInput, "NaN");
  }
}
