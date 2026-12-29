#include "tiangong2pro_analytical_ik/arm_ik.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <limits>

namespace tiangong2pro::analytical_ik
{
namespace
{
using Vec = Eigen::Vector3d;
using Mat = Eigen::Matrix3d;
constexpr double pi = 3.14159265358979323846;
constexpr double tool = 0.1048;
const Vec upper(0.020, 0, -0.300);
const Vec fore(-0.020, 0, -0.243);

const double elbowPhase = std::atan2(upper.dot(Vec::UnitY().cross(fore)), upper.dot(fore));
constexpr double singularTolerance = 1e-10;

Mat rx(double a) { return Eigen::AngleAxisd(a, Vec::UnitX()).toRotationMatrix(); }
Mat ry(double a) { return Eigen::AngleAxisd(a, Vec::UnitY()).toRotationMatrix(); }
Mat rz(double a) { return Eigen::AngleAxisd(a, Vec::UnitZ()).toRotationMatrix(); }

struct Mount
{
  Mat rotation;
  Vec shoulder;
  explicit Mount(Side side)
  {
    const double sign = side == Side::Left ? 1.0 : -1.0;
    rotation = rx(sign * 0.087266);
    shoulder = Vec(0, sign * 0.1444, 0.37712) + rotation * Vec(0, sign * 0.068, 0);
  }
};

// Same directed reference for both elbow branches. At vertical SW use waist +X.
Mat reference(const Vec & u)
{
  Mat frame;
  const Vec axis = std::hypot(u.x(), u.y()) < 1e-10 ? Vec::UnitX().eval() : Vec::UnitZ().eval();
  frame.col(0) = u.cross(axis.cross(u)).normalized();
  frame.col(1) = u.cross(frame.col(0));
  frame.col(2) = u;
  return frame;
}

std::pair<double, double> limits(Side side, int i)
{
  // The right arm mirrors shoulder roll and wrist roll.
  static const Joints lo = Joints(-170, -15, -170, -150, -170, -45, -95) * (pi / 180);
  static const Joints hi = Joints(170, 150, 170, 15, 170, 60, 75) * (pi / 180);
  const bool mirror = side == Side::Right && (i == 1 || i == 6);
  return {mirror ? -hi[i] : lo[i], mirror ? -lo[i] : hi[i]};
}

bool withinLimits(Side side, Joints & q)
{
  if (!q.allFinite()) {
    return false;
  }
  for (int i = 0; i < 7; ++i) {
    const auto [min, max] = limits(side, i);
    q[i] = std::remainder(q[i], 2 * pi);
    if (q[i] < min - 1e-10 || q[i] > max + 1e-10) {
      return false;
    }
    q[i] = std::clamp(q[i], min, max);
  }
  return true;
}
}  // namespace

State forward(Side side, const Joints & q)
{
  if (!q.allFinite()) {
    throw std::invalid_argument("Joint angles must be finite");
  }
  const Mount base(side);
  const Mat r3 = base.rotation * ry(q[0]) * rx(q[1]) * rz(q[2]);
  const Mat r4 = r3 * ry(q[3]);
  State s;
  s.elbow = base.shoulder + r3 * upper;
  s.wrist = s.elbow + r4 * fore;
  s.tcp.rotation = r4 * rz(q[4]) * ry(q[5]) * rx(q[6]);
  s.tcp.position = s.wrist - tool * s.tcp.rotation.col(2);
  const Mat ref = reference((s.wrist - base.shoulder).normalized());
  const Vec local = ref.transpose() * (s.elbow - base.shoulder);
  if (std::hypot(local.x(), local.y()) > 1e-8) {
    s.arm_angle = std::atan2(local.y(), local.x());
  }
  return s;
}

namespace
{
struct Geometry
{
  Mat shoulder_base;
  Mat wrist_base;
  double bend;
};

Status prepare(Side side, const Pose & tcp, Geometry & geometry)
{
  const Mat & r = tcp.rotation;
  if (!tcp.position.allFinite() || !r.allFinite() ||
    !r.isUnitary(1e-9) || std::abs(r.determinant() - 1.0) > 1e-9)
  {
    return Status::InvalidInput;
  }
  const Mount base(side);
  const Vec sw = tcp.position + tool * r.col(2) - base.shoulder;
  // upper.dot(Ry(q4) * fore) = |upper| |fore| cos(q4 - phase).
  const double cosine = (sw.squaredNorm() - upper.squaredNorm() - fore.squaredNorm()) /
    (2 * upper.norm() * fore.norm());
  if (std::abs(cosine) > 1.0 + 1e-12) {
    return Status::Unreachable;
  }
  if (std::abs(cosine) >= 1.0 - 1e-14) {
    return Status::UndefinedArmAngle;
  }
  geometry = {base.rotation.transpose() * reference(sw.normalized()),
    base.rotation.transpose() * r, std::acos(cosine)};
  return Status::Success;
}

Mat triangle(double q4)
{
  Mat local;
  local.col(2) = (upper + ry(q4) * fore).normalized();
  local.col(1) = local.col(2).cross(upper).normalized();
  local.col(0) = local.col(1).cross(local.col(2));
  return local;
}

Result solve(Side side, const Pose & tcp, const Geometry & g, double arm_angle)
{
  const Mat target = g.shoulder_base * rz(arm_angle);
  Result out{Status::NoFeasibleBranch, {}};
  for (double bend : {g.bend, -g.bend}) {
    const double q4 = elbowPhase + bend;
    const Mat shoulder = target * triangle(q4).transpose();
    const Mat wrist = ry(-q4) * shoulder.transpose() * g.wrist_base;
    // ZYX: the other wrist pitch branch is outside [-45, 60] degrees.
    const double q6 = std::atan2(-wrist(2,0), std::hypot(wrist(0,0), wrist(1,0)));
    const double q5 = std::atan2(wrist(1,0), wrist(0,0));
    const double q7 = std::atan2(wrist(2,1), wrist(2,2));
    // YXZ: both signs of cos(q2) can occur within the shoulder limits.
    const double c = std::hypot(shoulder(1,0), shoulder(1,1));
    for (double sign : {1.0, -1.0}) {
      const double q2 = std::atan2(-shoulder(1,2), sign * c);
      double q1, q3;
      if (c <= singularTolerance) {
        if (sign < 0) {
          break;
        }
        // At gimbal lock split q1 - sin(q2)*q3 equally.
        q1 = 0.5 * std::atan2(-shoulder(2,0), shoulder(0,0));
        q3 = -std::sin(q2) * q1;
      } else {
        q1 = std::atan2(sign * shoulder(0,2), sign * shoulder(2,2));
        q3 = std::atan2(sign * shoulder(1,0), sign * shoulder(1,1));
      }
      Joints q(q1, q2, q3, q4, q5, q6, q7);
      if (!withinLimits(side, q)) {
        continue;
      }
      const auto check = forward(side, q);
      if ((check.tcp.position - tcp.position).norm() <= 1e-8 &&
        (check.tcp.rotation - tcp.rotation).norm() <= 1e-8)
      {
        out.solutions.push_back(q);
        out.status = Status::Success;
      }
    }
  }
  return out;
}

}  // namespace

Result inverse(Side side, const Pose & tcp, double arm_angle)
{
  if (!std::isfinite(arm_angle)) {
    return {Status::InvalidInput, {}};
  }
  Geometry g;
  const Status status = prepare(side, tcp, g);
  if (status != Status::Success) {
    return {status, {}};
  }
  return solve(side, tcp, g, arm_angle);
}

Configuration configuration(const Joints & q)
{
  if (!q.allFinite()) {
    throw std::invalid_argument("Joint angles must be finite");
  }
  const auto sign = [](double v) {
    return v > singularTolerance ? 1 : (v < -singularTolerance ? -1 : 0);
  };
  return {sign(std::cos(q[1])), sign(std::sin(q[3] - elbowPhase)), sign(std::cos(q[5]))};
}

bool compatibleConfiguration(const Configuration & current, const Configuration & candidate)
{
  const auto compatible = [](int a, int b) { return a == 0 || b == 0 || a == b; };
  return compatible(current.shoulder, candidate.shoulder) &&
    compatible(current.elbow, candidate.elbow) &&
    compatible(current.wrist, candidate.wrist);
}

BranchHysteresis::BranchHysteresis(int required_cycles)
: required_cycles_(std::max(1, required_cycles))
{
}

void BranchHysteresis::reset()
{
  pending_cycles_ = 0;
  pending_.reset();
}

bool BranchHysteresis::accepts(const Configuration & current, const Configuration & candidate)
{
  if (compatibleConfiguration(current, candidate))
  {
    reset();
    return true;
  }
  if (pending_ && pending_->shoulder == candidate.shoulder &&
    pending_->elbow == candidate.elbow && pending_->wrist == candidate.wrist)
  {
    ++pending_cycles_;
  } else {
    pending_ = candidate;
    pending_cycles_ = 1;
  }
  if (pending_cycles_ < required_cycles_) {
    return false;
  }
  reset();
  return true;
}

namespace
{
template<class Function>
void forEachCandidate(const Result & candidates, const Joints & seed, Function consider)
{
  for (Joints q : candidates.solutions) {
    if (configuration(q).shoulder != 0) {
      consider(q);
      continue;
    }
    // At shoulder lock, project the previous (q1,q3) onto each feasible line
    // q1 - sin(q2)*q3 = gamma + 2*k*pi, including turns across the atan2 cut.
    const double sign = std::copysign(1.0, q[1]);
    const double gamma = q[0] - sign * q[2];
    constexpr double limit = 170 * pi / 180;
    for (int k = -1; k <= 1; ++k) {
      const double sum = gamma + 2 * pi * k;
      const double lo = std::max(-limit, sum - limit);
      const double hi = std::min(limit, sum + limit);
      if (lo > hi) {
        continue;
      }
      q[0] = std::clamp(0.5 * (seed[0] + sign * seed[2] + sum), lo, hi);
      q[2] = sign * (q[0] - sum);
      consider(q);
    }
  }
}

bool validSeed(Side side, const Joints & previous, double max_step)
{
  Joints seed = previous;
  return std::isfinite(max_step) && max_step > 0 && withinLimits(side, seed) &&
    (seed - previous).cwiseAbs().maxCoeff() <= 1e-10;
}

bool changedBranch(Configuration a, Configuration b)
{
  return a.shoulder * b.shoulder < 0 || a.elbow * b.elbow < 0 || a.wrist * b.wrist < 0;
}
}  // namespace

Selection inverseContinuous(Side side, const Pose & tcp, double arm_angle,
  const Joints & previous, double max_step)
{
  const auto & seed = previous;
  if (!validSeed(side, seed, max_step))
  {
    return {Status::InvalidInput, {}};
  }
  const auto candidates = inverse(side, tcp, arm_angle);
  if (candidates.status != Status::Success) {
    return {candidates.status, {}};
  }
  const auto prior = configuration(seed);
  Selection best{Status::StepExceeded, {}};
  double best_distance = 0;
  bool best_changed = false;
  const auto consider = [&](const Joints & q) {
    // These are bounded joints: +169 to -169 degrees is NOT a 22-degree move.
    const Joints delta = q - seed;
    if (delta.cwiseAbs().maxCoeff() > max_step) {
      return;
    }
    const auto gc = configuration(q);
    const bool changed = changedBranch(prior, gc);
    const double distance = delta.squaredNorm();
    if (!best.joints || (best_changed && !changed) ||
      (best_changed == changed && distance < best_distance))
    {
      best = {Status::Success, q, gc};
      best_distance = distance;
      best_changed = changed;
    }
  };
  forEachCandidate(candidates, seed, consider);
  return best;
}
namespace
{
// Each matrix entry is A*cos(k) + B*sin(k) + C. Values at 0, pi/2, pi
// recover all coefficients exactly in real arithmetic, without an angular grid.
void addCuts(std::vector<double> & cuts, Side side, const Geometry & g, double q4,
  const Joints * seed, double step)
{
  const Mat local = triangle(q4);
  const auto entries = [&](double k) {
    const Mat s = g.shoulder_base * rz(k) * local.transpose();
    const Mat w = ry(-q4) * s.transpose() * g.wrist_base;
    Eigen::Matrix<double, 10, 1> v;
    v << s(0,2), s(2,2), -s(1,2), s(1,0), s(1,1),
         w(1,0), w(0,0), -w(2,0), w(2,1), w(2,2);
    return v;
  };
  const auto zero = entries(0);
  const auto half = entries(pi/2);
  const auto opposite = entries(pi);
  const auto roots = [&](double f0, double f90, double f180) {
    const double c = (f0 + f180) / 2;
    const double a = (f0 - f180) / 2;
    const double b = f90 - c;
    const double radius = std::hypot(a, b);
    if (radius < 1e-14 || std::abs(c) > radius + 1e-14) {
      return;
    }
    const double phase = std::atan2(b, a);
    const double offset = std::acos(std::clamp(-c / radius, -1.0, 1.0));
    for (double root : {phase - offset, phase + offset}) {
      const double angle = std::remainder(root, 2*pi);
      if (std::abs(angle) < pi - 1e-12) {
        cuts.push_back(angle);
      }
    }
  };
  // atan2(y,x) = limit implies y*cos(limit) - x*sin(limit) = 0.
  // Extra roots at the opposite ray are removed by the feasibility sweep.
  const auto boundary = [&](int i, double limit) {
    const auto evaluate = [&](const auto & v) {
      if (i == 2 || i == 7) {
        return v[i] - std::sin(limit);
      }
      return v[i] * std::cos(limit) - v[i+1] * std::sin(limit);
    };
    roots(evaluate(zero), evaluate(half), evaluate(opposite));
  };
  constexpr int indices[] = {0, 2, 3, -1, 5, 7, 8};
  for (int joint = 0; joint < 7; ++joint) {
    if (joint == 3) {
      continue;  // q4 is constant on each elbow branch.
    }
    const auto [lo, hi] = limits(side, joint);
    boundary(indices[joint], lo);
    boundary(indices[joint], hi);
    if (seed) {
      for (double limit : {(*seed)[joint] - step, (*seed)[joint] + step}) {
        if (limit > lo && limit < hi) {
          boundary(indices[joint], limit);
        }
      }
    }
  }
  // At shoulder lock both atan2 arguments vanish; use simple roots instead
  // of the ill-conditioned tangency of sin(q2) with +/-1.
  roots(zero[0], half[0], opposite[0]);
  roots(zero[1], half[1], opposite[1]);
}

void append(std::vector<ArmAngleInterval> & intervals, ArmAngleInterval part)
{
  if (!intervals.empty() && intervals.back().upper == part.lower &&
    (intervals.back().include_upper || part.include_lower))
  {
    intervals.back().upper = part.upper;
    intervals.back().include_upper = part.include_upper;
  } else {
    intervals.push_back(part);
  }
}
}  // namespace

bool ArmAngleInterval::contains(double angle) const
{
  if (!std::isfinite(angle)) {
    return false;
  }
  const double k = std::remainder(angle, 2*pi);
  const auto inside = [&](double x) {
    // Independent atan2 and root evaluations differ by a few ulps at a cut.
    if (std::abs(x - lower) <= 1e-12) {
      return include_lower;
    }
    if (std::abs(x - upper) <= 1e-12) {
      return include_upper;
    }
    return x > lower && x < upper;
  };
  return inside(k) || (std::abs(k) == pi && inside(-k));
}

namespace
{
FeasibleArmAngles domainFor(Side side, const Pose & tcp, const Geometry & g,
  const Joints * seed, double step)
{
  FeasibleArmAngles result{Status::Success, {}, {}};
  bool any_solution = false;
  std::vector<double> cuts{-pi, pi};
  const auto [lo, hi] = limits(side, 3);
  for (double q4 : {elbowPhase - g.bend, elbowPhase + g.bend}) {
    if (q4 >= lo - 1e-10 && q4 <= hi + 1e-10) {
      addCuts(cuts, side, g, q4, seed, step);
    }
  }
  std::sort(cuts.begin(), cuts.end());
  cuts.erase(std::unique(cuts.begin(), cuts.end(),
    [](double a, double b) { return std::abs(a - b) <= 1e-12; }), cuts.end());

  // Test cuts separately to retain isolated solutions and open branch endpoints.
  const auto classify = [&](ArmAngleInterval part) {
    const auto valid = solve(side, tcp, g, (part.lower + part.upper) / 2);
    if (valid.solutions.empty()) {
      return;
    }
    any_solution = true;
    bool accepted = false;
    forEachCandidate(valid, seed ? *seed : valid.solutions.front(), [&](const Joints & q) {
      if (seed && (q - *seed).cwiseAbs().maxCoeff() > step) {
        return;
      }
      accepted = true;
      const auto gc = configuration(q);
      const auto same = [&](const BranchIntervals & item) {
        const auto & c = item.configuration;
        return c.shoulder == gc.shoulder && c.elbow == gc.elbow && c.wrist == gc.wrist;
      };
      auto it = std::find_if(result.branches.begin(), result.branches.end(), same);
      if (it == result.branches.end()) {
        result.branches.push_back({gc, {part}});
      } else if (it->intervals.back().upper != part.upper ||
        it->intervals.back().include_upper != part.include_upper) {
        append(it->intervals, part);
      }
    });
    if (accepted) {
      append(result.intervals, part);
    }
  };
  for (std::size_t i = 0; i < cuts.size(); ++i) {
    if (i > 0) {
      classify({cuts[i-1], cuts[i], false, false});
    }
    classify({cuts[i], cuts[i], true, true});
  }
  if (result.intervals.empty()) {
    result.status = any_solution ? Status::StepExceeded : Status::NoFeasibleBranch;
  }
  return result;
}

double square(double x) { return x*x; }

double objective(Side side, const Joints & seed, const Joints & q, double angle_delta,
  bool changed, const AngleWeights & weights)
{
  // Zero penalty beyond ten degrees of joint clearance. The trigonometric
  // terms measure proximity to branch mergers, not a Jacobian condition number.
  const double margin = pi/18;
  double limits_cost = 0;
  for (int i = 0; i < 7; ++i) {
    const auto [lo, hi] = limits(side, i);
    const double clearance = std::min(q[i] - lo, hi - q[i]);
    limits_cost += square(std::max(0.0, 1 - clearance / margin));
  }
  double singularity = 0;
  for (double factor : {std::cos(q[1]), std::sin(q[3] - elbowPhase), std::cos(q[5])}) {
    singularity += square(std::max(0.0, 1 - std::abs(factor) / std::sin(margin)));
  }
  const double roll = side == Side::Left ? 0.17 : -0.17;
  const double posture = square(q[1] - roll) + square(q[3] + pi/3) +
    0.25 * (square(q[0]) + square(q[2]) + square(q[4]) + square(q[5]) + square(q[6]));
  return weights.motion * (q - seed).squaredNorm() +
    weights.arm_angle * square(angle_delta) + weights.limits * limits_cost +
    weights.singularity * singularity + weights.posture * posture +
    weights.branch_change * changed;
}
}  // namespace

FeasibleArmAngles feasibleArmAngles(Side side, const Pose & tcp)
{
  Geometry g;
  const auto status = prepare(side, tcp, g);
  if (status != Status::Success) {
    return {status, {}, {}};
  }
  return domainFor(side, tcp, g, nullptr, 0);
}

OptimalSelection inverseOptimal(Side side, const Pose & tcp, const Joints & previous,
  double max_step, const AngleWeights & weights)
{
  for (double w : {weights.motion, weights.arm_angle, weights.limits, weights.singularity,
      weights.posture, weights.branch_change}) {
    if (!std::isfinite(w) || w < 0) {
      return {Status::InvalidInput, {}};
    }
  }
  if (!validSeed(side, previous, max_step) || weights.motion == 0) {
    return {Status::InvalidInput, {}};
  }
  Geometry g;
  const auto status = prepare(side, tcp, g);
  if (status != Status::Success) {
    return {status, {}};
  }
  const auto domain = domainFor(side, tcp, g, &previous, max_step);
  if (domain.status != Status::Success) {
    return {domain.status, {}};
  }

  const auto prior = configuration(previous);
  const auto prior_angle = forward(side, previous).arm_angle;
  OptimalSelection best{Status::StepExceeded, {}};
  const double infinity = std::numeric_limits<double>::infinity();
  for (const auto & branch : domain.branches) {
    const auto gc = branch.configuration;
    const auto evaluate = [&](double angle) {
      double value = infinity;
      const double delta = prior_angle ? std::remainder(angle - *prior_angle, 2*pi) : 0;
      forEachCandidate(solve(side, tcp, g, angle), previous, [&](const Joints & q) {
        const auto c = configuration(q);
        if (c.shoulder != gc.shoulder || c.elbow != gc.elbow || c.wrist != gc.wrist ||
          (q - previous).cwiseAbs().maxCoeff() > max_step) {
          return;
        }
        const double cost = objective(side, previous, q, delta, changedBranch(prior, gc), weights);
        if (!std::isfinite(cost)) {
          return;
        }
        value = std::min(value, cost);
        if (!best.joints || cost < best.cost) {
          best = {Status::Success, q, gc, angle, cost};
        }
      });
      return value;
    };
    for (const auto & range : branch.intervals) {
      const double width = range.upper - range.lower;
      if (width == 0) {
        evaluate(range.lower);
        continue;
      }
      if (prior_angle && range.contains(*prior_angle)) {
        evaluate(*prior_angle);
      }
      // Bracket sampled local minima within every step-feasible interval,
      // including one-sided minima. Never search across an infeasible gap.
      const int n = std::max(2, static_cast<int>(std::ceil(width / (pi/36))));
      const auto x = [&](int i) { return i == n ? range.upper : range.lower + width*i/n; };
      std::vector<double> values(n+1, infinity);
      for (int i = 0; i <= n; ++i) {
        if ((i != 0 || range.include_lower) && (i != n || range.include_upper)) {
          values[i] = evaluate(x(i));
        }
      }
      for (int i = 0; i <= n; ++i) {
        if (!std::isfinite(values[i]) || (i > 0 && values[i-1] < values[i]) ||
          (i < n && values[i+1] < values[i])) {
          continue;
        }
        double a = x(std::max(0, i-1)), b = x(std::min(n, i+1));
        constexpr double ratio = 0.6180339887498949;
        double l = b - ratio*(b-a), r = a + ratio*(b-a);
        double fl = evaluate(l), fr = evaluate(r);
        while (b-a > 1e-6) {
          if (fl < fr) {
            b = r;
            r = l;
            fr = fl;
            l = b - ratio*(b-a);
            fl = evaluate(l);
          } else {
            a = l;
            l = r;
            fl = fr;
            r = a + ratio*(b-a);
            fr = evaluate(r);
          }
        }
      }
    }
  }
  return best;
}
}  // namespace tiangong2pro::analytical_ik
