#include <cstdint>
#include <exception>
#include <mutex>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <mocap_base/MoCapDriverBase.h>

namespace {
builtin_interfaces::msg::Time timeFromSeconds(double seconds)
{
  constexpr int64_t nanoseconds_per_second = 1000000000LL;
  const int64_t nanoseconds = static_cast<int64_t>(seconds * nanoseconds_per_second);
  builtin_interfaces::msg::Time message;
  message.sec = static_cast<int32_t>(nanoseconds / nanoseconds_per_second);
  message.nanosec = static_cast<uint32_t>(nanoseconds % nanoseconds_per_second);
  return message;
}
void setQuaternion(geometry_msgs::msg::Quaternion & message, const Eigen::Quaterniond & value)
{
  message.x = value.x(); message.y = value.y(); message.z = value.z(); message.w = value.w();
}
void setPoint(geometry_msgs::msg::Point & message, const Eigen::Vector3d & value)
{
  message.x = value.x(); message.y = value.y(); message.z = value.z();
}
void setVector(geometry_msgs::msg::Vector3 & message, const Eigen::Vector3d & value)
{
  message.x = value.x(); message.y = value.y(); message.z = value.z();
}
}  // namespace

namespace mocap {
Subject::Subject(const rclcpp::Node::SharedPtr & node, const std::string & sub_name,
                 const std::string & parent_frame)
: name(sub_name), status(LOST), node(node), parent_frame(parent_frame)
{
  try {
    raw_publisher = node->create_publisher<geometry_msgs::msg::PoseStamped>(
      "~/" + name + "/pose", rclcpp::QoS(1));
    filtered_publisher = node->create_publisher<nav_msgs::msg::Odometry>(
      "~/" + name + "/odom", rclcpp::QoS(1));
    velocity_publisher = node->create_publisher<geometry_msgs::msg::TwistStamped>(
      "~/" + name + "/velocity", rclcpp::QoS(1));
  } catch (const std::exception & exception) {
    RCLCPP_ERROR(node->get_logger(), "Invalid subject name '%s': %s",
                 name.c_str(), exception.what());
    throw;
  }
}
const std::string & Subject::getName() { std::shared_lock<std::shared_mutex> lock(mutex); return name; }
void Subject::setName(const std::string & sub_name) { std::unique_lock<std::shared_mutex> lock(mutex); name = sub_name; }
const Subject::Status & Subject::getStatus() { std::shared_lock<std::shared_mutex> lock(mutex); return status; }
void Subject::enable() {
  std::unique_lock<std::shared_mutex> lock(mutex); status = INITIALIZING;
  RCLCPP_INFO(node->get_logger(), "Initializing subject %s", name.c_str());
}
void Subject::disable() {
  std::unique_lock<std::shared_mutex> lock(mutex); kFilter.reset(); status = LOST;
  RCLCPP_WARN(node->get_logger(), "Lost track of subject %s", name.c_str());
}
const Eigen::Quaterniond & Subject::getAttitude() { std::shared_lock<std::shared_mutex> lock(mutex); return kFilter.attitude; }
const Eigen::Vector3d & Subject::getPosition() { std::shared_lock<std::shared_mutex> lock(mutex); return kFilter.position; }
const Eigen::Vector3d & Subject::getAngularVel() { std::shared_lock<std::shared_mutex> lock(mutex); return kFilter.angular_vel; }
const Eigen::Vector3d & Subject::getLinearVel() { std::shared_lock<std::shared_mutex> lock(mutex); return kFilter.linear_vel; }
bool Subject::setParameters(const Eigen::Matrix<double, 12, 12> & input_covariance,
                            const Eigen::Matrix<double, 6, 6> & measurement_covariance,
                            const int & frequency) {
  std::unique_lock<std::shared_mutex> lock(mutex);
  return kFilter.init(input_covariance, measurement_covariance, frequency);
}
void Subject::processNewMeasurement(const double & time, const Eigen::Quaterniond & attitude,
                                    const Eigen::Vector3d & position) {
  std::unique_lock<std::shared_mutex> lock(mutex);
  geometry_msgs::msg::PoseStamped raw_pose;
  raw_pose.header.stamp = timeFromSeconds(time); raw_pose.header.frame_id = parent_frame;
  setQuaternion(raw_pose.pose.orientation, attitude); setPoint(raw_pose.pose.position, position);
  raw_publisher->publish(raw_pose);
  if (!kFilter.isReady()) { status = INITIALIZING; kFilter.prepareInitialCondition(time, attitude, position); return; }
  status = TRACKED; kFilter.prediction(time); kFilter.update(attitude, position);
  // The filter estimates both velocities in the fixed (parent) frame.
  // nav_msgs/Odometry expects the twist in child_frame_id (the body), so
  // BOTH the linear and the angular velocity are rotated into the body frame
  // using the filtered attitude (R_BW = R_WB^T).
  const Eigen::Matrix3d parent_to_child = kFilter.attitude.toRotationMatrix().transpose();
  nav_msgs::msg::Odometry filtered_odometry;
  filtered_odometry.header.stamp = timeFromSeconds(time);
  filtered_odometry.header.frame_id = parent_frame;
  filtered_odometry.child_frame_id = name + "/base_link";
  setQuaternion(filtered_odometry.pose.pose.orientation, kFilter.attitude);
  setPoint(filtered_odometry.pose.pose.position, kFilter.position);
  setVector(filtered_odometry.twist.twist.angular, parent_to_child * kFilter.angular_vel);
  setVector(filtered_odometry.twist.twist.linear, parent_to_child * kFilter.linear_vel);
  Eigen::Map<Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> pose_covariance(filtered_odometry.pose.covariance.data());
  Eigen::Map<Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> velocity_covariance(filtered_odometry.twist.covariance.data());
  pose_covariance.topLeftCorner<3, 3>() = kFilter.state_cov.block<3, 3>(3, 3);
  pose_covariance.topRightCorner<3, 3>() = kFilter.state_cov.block<3, 3>(3, 0);
  pose_covariance.bottomLeftCorner<3, 3>() = kFilter.state_cov.block<3, 3>(0, 3);
  pose_covariance.bottomRightCorner<3, 3>() = kFilter.state_cov.block<3, 3>(0, 0);
  velocity_covariance.topLeftCorner<3, 3>() = kFilter.state_cov.block<3, 3>(9, 9);
  velocity_covariance.topRightCorner<3, 3>() = kFilter.state_cov.block<3, 3>(9, 6);
  velocity_covariance.bottomLeftCorner<3, 3>() = kFilter.state_cov.block<3, 3>(6, 9);
  velocity_covariance.bottomRightCorner<3, 3>() = kFilter.state_cov.block<3, 3>(6, 6);
  Eigen::Matrix<double, 6, 6, Eigen::RowMajor> rotation =
    Eigen::Matrix<double, 6, 6, Eigen::RowMajor>::Zero();
  rotation.block<3, 3>(0, 0) = parent_to_child;
  rotation.block<3, 3>(3, 3) = parent_to_child;
  velocity_covariance = rotation * velocity_covariance * rotation.transpose();
  filtered_publisher->publish(filtered_odometry);
  geometry_msgs::msg::TwistStamped velocity;
  velocity.header.stamp = timeFromSeconds(time); velocity.header.frame_id = parent_frame;
  setVector(velocity.twist.angular, kFilter.angular_vel); setVector(velocity.twist.linear, kFilter.linear_vel);
  velocity_publisher->publish(velocity);
}
void Markers::init(const rclcpp::Node::SharedPtr & node, const std::string & parent_frame) {
  this->node = node; this->parent_frame = parent_frame;
  publisher = node->create_publisher<mocap_base::msg::MarkerList>("~/markers", rclcpp::QoS(1));
}
void Markers::processNewMeasurement(const double & time, const std::vector<mocap_base::msg::Marker> & markers) {
  if (!node) { return; }
  mocap_base::msg::MarkerList marker_list;
  marker_list.markers = markers; marker_list.header.frame_id = parent_frame;
  marker_list.header.stamp = timeFromSeconds(time); publisher->publish(marker_list);
}
MoCapDriverBase::MoCapDriverBase(rclcpp::Node::SharedPtr node)
: node(std::move(node)), frame_rate(100), publish_tf(false), fixed_frame_id("mocap") {
  tf_publisher = std::make_unique<tf2_ros::TransformBroadcaster>(this->node);
}
}  // namespace mocap
