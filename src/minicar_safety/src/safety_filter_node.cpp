// ROS 2 node wrapping SafetyFilter. It is the only publisher of /cmd_vel.
//
//   sub  /proposal/cmd_vel  geometry_msgs/Twist   proposals (controller or policy)
//   sub  /tags/range        std_msgs/Float32      closest tag range, NaN if none
//   sub  /safety/estop      std_msgs/Bool         true latches the e-stop
//   srv  /safety/reset      std_srvs/Trigger      clears the e-stop
//   pub  /cmd_vel           geometry_msgs/Twist   filtered command, at `rate` Hz
//   pub  /safety/estopped   std_msgs/Bool         latched state
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>

#include "geometry_msgs/msg/twist.hpp"
#include "minicar_safety/safety_filter.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/float32.hpp"
#include "std_srvs/srv/trigger.hpp"

using namespace std::chrono_literals;

class SafetyFilterNode : public rclcpp::Node
{
public:
  SafetyFilterNode()
  : Node("safety_filter")
  {
    minicar_safety::SafetyLimits L;
    L.v_max = declare_parameter("v_max", L.v_max);
    L.w_max = declare_parameter("w_max", L.w_max);
    L.a_max = declare_parameter("a_max", L.a_max);
    L.a_brake = declare_parameter("a_brake", L.a_brake);
    L.alpha_max = declare_parameter("alpha_max", L.alpha_max);
    L.alpha_brake = declare_parameter("alpha_brake", L.alpha_brake);
    L.wheel_v_max = declare_parameter("wheel_v_max", L.wheel_v_max);
    L.track_width = declare_parameter("track_width", L.track_width);
    L.timeout = declare_parameter("timeout", L.timeout);
    L.standoff = declare_parameter("standoff", L.standoff);
    range_timeout_ = declare_parameter("range_timeout", 0.5);
    const double rate = declare_parameter("rate", 50.0);
    if (L.a_brake < L.a_max || L.alpha_brake < L.alpha_max || L.v_max <= 0 || L.wheel_v_max <= 0) {
      throw std::invalid_argument("inconsistent safety limits");
    }
    filter_ = std::make_unique<minicar_safety::SafetyFilter>(L);

    pub_ = create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);
    estop_pub_ = create_publisher<std_msgs::msg::Bool>(
      "/safety/estopped", rclcpp::QoS(1).transient_local());
    prop_sub_ = create_subscription<geometry_msgs::msg::Twist>(
      "/proposal/cmd_vel", 10, [this](geometry_msgs::msg::Twist::ConstSharedPtr m) {
        filter_->propose(m->linear.x, m->angular.z, now_s());
      });
    range_sub_ = create_subscription<std_msgs::msg::Float32>(
      "/tags/range", 10, [this](std_msgs::msg::Float32::ConstSharedPtr m) {
        range_ = m->data;
        range_t_ = now_s();
      });
    estop_sub_ = create_subscription<std_msgs::msg::Bool>(
      "/safety/estop", 10, [this](std_msgs::msg::Bool::ConstSharedPtr m) {
        if (m->data) {
          filter_->estop();
          RCLCPP_WARN(get_logger(), "E-STOP latched");
          publish_estop();
        }
      });
    reset_srv_ = create_service<std_srvs::srv::Trigger>(
      "/safety/reset",
      [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
      std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
        filter_->reset_estop();
        res->success = true;
        res->message = "e-stop cleared";
        RCLCPP_INFO(get_logger(), "E-STOP cleared");
        publish_estop();
      });
    timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / rate), [this]() {tick();});
    publish_estop();
    RCLCPP_INFO(
      get_logger(), "safety filter up: v_max=%.2f w_max=%.2f a_max=%.2f timeout=%.2f standoff=%.2f",
      L.v_max, L.w_max, L.a_max, L.timeout, L.standoff);
  }

private:
  double now_s() {return get_clock()->now().seconds();}

  void tick()
  {
    const double t = now_s();
    double rng = std::numeric_limits<double>::quiet_NaN();
    if (t - range_t_ < range_timeout_) {rng = range_;}
    auto out = filter_->update(t, rng);
    geometry_msgs::msg::Twist cmd;
    cmd.linear.x = out.first;
    cmd.angular.z = out.second;
    pub_->publish(cmd);
  }

  void publish_estop()
  {
    std_msgs::msg::Bool m;
    m.data = filter_->estopped();
    estop_pub_->publish(m);
  }

  std::unique_ptr<minicar_safety::SafetyFilter> filter_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr estop_pub_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr prop_sub_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr range_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr estop_sub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_srv_;
  rclcpp::TimerBase::SharedPtr timer_;
  double range_ = std::numeric_limits<double>::quiet_NaN();
  double range_t_ = -1e9;
  double range_timeout_ = 0.5;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<SafetyFilterNode>());
  rclcpp::shutdown();
  return 0;
}
