// Safety filter: the final authority over wheel commands.
//
// C++ twin of minicar_core/safety.py (the batch simulator uses the Python
// one). Semantics must match line for line; test/test_parity.py checks that
// the two agree on random command streams. Order of operations per tick:
//   1. e-stop latched           -> output exactly 0 (no ramp), state reset
//   2. stale proposal (timeout) -> target 0
//   3. non-finite proposal      -> target 0 (fault counted)
//   4. standoff: tag range known and < standoff -> forward v <= 0
//   5. clamp |v|, |w|; scale (v, w) together into the per-wheel speed limit
//   6. rate limit v and w (speed up <= a_max*dt, slow down <= a_brake*dt;
//      a sign change stops at zero for one tick)
//   7. if the rate-limited point leaves the wheel diamond, pull it back along
//      the segment from the previous output (closed form)
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace minicar_safety
{

struct SafetyLimits
{
  double v_max = 0.40;        // m/s
  double w_max = 1.8;         // rad/s
  double a_max = 0.6;         // m/s^2
  double a_brake = 1.2;       // m/s^2
  double alpha_max = 4.0;     // rad/s^2
  double alpha_brake = 8.0;   // rad/s^2
  double wheel_v_max = 0.5;   // m/s rim speed per wheel
  double track_width = 0.36;  // m
  double timeout = 0.25;      // s
  double standoff = 0.20;     // m
  double max_dt = 0.1;        // s
};

inline double rate_limit(double prev, double target, double up, double down)
{
  if (prev > 0.0) {
    if (target >= prev) {return std::min(target, prev + up);}
    return std::max(std::max(target, 0.0), prev - down);
  }
  if (prev < 0.0) {
    if (target <= prev) {return std::max(target, prev - up);}
    return std::min(std::min(target, 0.0), prev + down);
  }
  return std::max(-up, std::min(up, target));
}

class SafetyFilter
{
public:
  explicit SafetyFilter(const SafetyLimits & limits = SafetyLimits())
  : lim_(limits) {}

  void propose(double v, double w, double t)
  {
    prop_v_ = v;
    prop_w_ = w;
    prop_t_ = t;
    has_prop_ = true;
  }
  void estop() {estopped_ = true;}
  void reset_estop() {estopped_ = false;}
  bool estopped() const {return estopped_;}
  double v() const {return v_;}
  double w() const {return w_;}
  long faults() const {return faults_;}
  long interventions() const {return interventions_;}
  const SafetyLimits & limits() const {return lim_;}

  std::pair<double, double> update(double t, double tag_range = std::numeric_limits<double>::quiet_NaN())
  {
    const SafetyLimits & L = lim_;
    double dt = has_last_t_ ? std::min(std::max(t - last_t_, 0.0), L.max_dt) : 0.0;
    last_t_ = t;
    has_last_t_ = true;
    if (estopped_) {
      v_ = 0.0;
      w_ = 0.0;
      return {0.0, 0.0};
    }
    double tv = 0.0, tw = 0.0;
    if (has_prop_ && !(t - prop_t_ > L.timeout)) {
      tv = prop_v_;
      tw = prop_w_;
      if (!(std::isfinite(tv) && std::isfinite(tw))) {
        ++faults_;
        tv = 0.0;
        tw = 0.0;
      }
    }
    const double req_v = tv, req_w = tw;
    if (std::isfinite(tag_range) && tag_range < L.standoff) {tv = std::min(tv, 0.0);}
    tv = std::max(-L.v_max, std::min(L.v_max, tv));
    tw = std::max(-L.w_max, std::min(L.w_max, tw));
    wheel_scale(tv, tw);
    if (tv != req_v || tw != req_w) {++interventions_;}
    double nv = rate_limit(v_, tv, L.a_max * dt, L.a_brake * dt);
    double nw = rate_limit(w_, tw, L.alpha_max * dt, L.alpha_brake * dt);
    if (!wheel_ok(nv, nw)) {
      const double s = segment_limit(v_, w_, nv, nw);
      nv = v_ + s * (nv - v_);
      nw = w_ + s * (nw - w_);
    }
    v_ = nv;
    w_ = nw;
    return {nv, nw};
  }

private:
  bool wheel_ok(double v, double w) const
  {
    const double h = lim_.track_width / 2.0;
    return std::abs(v - w * h) <= lim_.wheel_v_max + 1e-12 &&
           std::abs(v + w * h) <= lim_.wheel_v_max + 1e-12;
  }
  void wheel_scale(double & v, double & w) const
  {
    const double h = lim_.track_width / 2.0;
    const double m = std::max(std::abs(v - w * h), std::abs(v + w * h));
    if (m > lim_.wheel_v_max) {
      const double s = lim_.wheel_v_max / m;
      v *= s;
      w *= s;
    }
  }
  double segment_limit(double v0, double w0, double v1, double w1) const
  {
    const double h = lim_.track_width / 2.0;
    const double W = lim_.wheel_v_max;
    double s = 1.0;
    const double f[2][2] = {{v0 - w0 * h, v1 - w1 * h}, {v0 + w0 * h, v1 + w1 * h}};
    for (const auto & p : f) {
      const double f0 = p[0], f1 = p[1];
      if (std::abs(f1) > W && f1 != f0) {
        const double bound = f1 > 0 ? W : -W;
        s = std::min(s, std::max(0.0, (bound - f0) / (f1 - f0)));
      }
    }
    return s;
  }

  SafetyLimits lim_;
  double v_ = 0.0, w_ = 0.0;
  bool estopped_ = false;
  double prop_v_ = 0.0, prop_w_ = 0.0, prop_t_ = 0.0;
  bool has_prop_ = false;
  double last_t_ = 0.0;
  bool has_last_t_ = false;
  long faults_ = 0;
  long interventions_ = 0;
};

}  // namespace minicar_safety
