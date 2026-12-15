#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>

#include "minicar_safety/safety_filter.hpp"

using minicar_safety::SafetyFilter;
using minicar_safety::SafetyLimits;

namespace
{
constexpr double kEps = 1e-9;

void check_bounds(const SafetyLimits & L, double v, double w)
{
  const double h = L.track_width / 2.0;
  ASSERT_TRUE(std::isfinite(v) && std::isfinite(w));
  ASSERT_LE(std::abs(v), L.v_max + kEps);
  ASSERT_LE(std::abs(w), L.w_max + kEps);
  ASSERT_LE(std::abs(v - w * h), L.wheel_v_max + kEps);
  ASSERT_LE(std::abs(v + w * h), L.wheel_v_max + kEps);
}
}  // namespace

TEST(SafetyFilter, RandomStreamsRespectAllLimits)
{
  std::mt19937 gen(42);
  std::uniform_real_distribution<double> big(-1e3, 1e3), dt(0.0, 0.2), u(0.0, 1.0);
  SafetyLimits L;
  for (int run = 0; run < 200; ++run) {
    SafetyFilter f(L);
    double t = 0.0, pv = 0.0, pw = 0.0;
    for (int k = 0; k < 200; ++k) {
      const double step = dt(gen);
      t += step;
      double v = big(gen), w = big(gen);
      if (u(gen) < 0.05) {v = std::numeric_limits<double>::quiet_NaN();}
      if (u(gen) < 0.05) {w = std::numeric_limits<double>::infinity();}
      if (u(gen) < 0.8) {f.propose(v, w, t);}
      const double rng = u(gen) < 0.5 ? std::numeric_limits<double>::quiet_NaN() : 3.0 * u(gen);
      auto out = f.update(t, rng);
      check_bounds(L, out.first, out.second);
      const double dtc = std::min(step, L.max_dt);
      ASSERT_LE(std::abs(out.first) - std::abs(pv), L.a_max * dtc + kEps);
      ASSERT_LE(std::abs(out.second) - std::abs(pw), L.alpha_max * dtc + kEps);
      ASSERT_LE(std::abs(out.first - pv), L.a_brake * dtc + kEps);
      ASSERT_LE(std::abs(out.second - pw), L.alpha_brake * dtc + kEps);
      if (std::isfinite(rng) && rng < L.standoff) {
        ASSERT_TRUE(out.first <= pv + kEps || out.first <= 0.0);
      }
      pv = out.first;
      pw = out.second;
    }
  }
}

TEST(SafetyFilter, EstopIsImmediateAndLatched)
{
  SafetyFilter f;
  double t = 0.0;
  for (int k = 0; k < 50; ++k) {
    t += 0.02;
    f.propose(0.4, 1.0, t);
    f.update(t);
  }
  ASSERT_GT(f.v(), 0.1);
  f.estop();
  for (int k = 0; k < 20; ++k) {
    t += 0.02;
    f.propose(0.4, 1.0, t);
    auto out = f.update(t);
    EXPECT_EQ(out.first, 0.0);
    EXPECT_EQ(out.second, 0.0);
  }
  f.reset_estop();
  t += 0.02;
  f.propose(0.4, 0.0, t);
  auto out = f.update(t);
  EXPECT_GT(out.first, 0.0);
  EXPECT_LE(out.first, f.limits().a_max * 0.02 + kEps);
}

TEST(SafetyFilter, TimeoutStopsTheCar)
{
  SafetyFilter f;
  double t = 0.0;
  for (int k = 0; k < 60; ++k) {
    t += 0.02;
    f.propose(10.0, 0.0, t);
    f.update(t);
  }
  EXPECT_NEAR(f.v(), f.limits().v_max, 1e-9);
  const double t_last = t;
  while (t < t_last + f.limits().timeout + f.limits().v_max / f.limits().a_brake + 0.05) {
    t += 0.02;
    f.update(t);
  }
  EXPECT_EQ(f.v(), 0.0);
}

TEST(SafetyFilter, StandoffBlocksForward)
{
  SafetyFilter f;
  double t = 0.0;
  for (int k = 0; k < 50; ++k) {
    t += 0.02;
    f.propose(0.3, 0.0, t);
    EXPECT_LE(f.update(t, 0.1).first, 0.0);
  }
}

TEST(SafetyFilter, NanCountsAsFault)
{
  SafetyFilter f;
  f.propose(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0);
  auto out = f.update(0.0);
  EXPECT_EQ(out.first, 0.0);
  EXPECT_EQ(f.faults(), 1);
}
