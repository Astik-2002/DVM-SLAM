#include "System.h"
#include "cv_bridge/cv_bridge.h"
#include "opencv2/highgui/highgui.hpp"
#include "orb_slam3_mono_imu.h"
#include "backward.hpp"
#define BACKWARD_HAS_DW 1
namespace backward { backward::SignalHandling sh; }

#include <rclcpp/qos.hpp>
#include <rclcpp/executors/multi_threaded_executor.hpp>
#include <atomic>
#include <mutex>
#include <deque>
#include <algorithm>

using namespace std;

class OrbSlam3MonoIMU : public OrbSlam3IMUWrapper {
public:
  OrbSlam3MonoIMU()
    : OrbSlam3IMUWrapper("orb_slam3_mono_imu", ORB_SLAM3::System::IMU_MONOCULAR),
      running_(true)
  {
    // Parameters (tweakable)
    this->declare_parameter("imageTopic", "/camera/camera/color/image_raw");
    this->declare_parameter("imuTopic", "/camera/camera/imu");
    this->declare_parameter("reliableImageTransport", true);
    this->declare_parameter("compressedImage", false);
    this->declare_parameter("imu_tolerance_sec", 0.01);      // how far ahead IMU can be (s)
    this->declare_parameter("max_allowed_time_diff_sec", 0.5); // drop frames/imus older than this
    this->declare_parameter("imu_qos_depth", 2000);

    string imageTopic = this->get_parameter("imageTopic").as_string();
    string imuTopic = this->get_parameter("imuTopic").as_string();
    bool reliableImageTransport = this->get_parameter("reliableImageTransport").as_bool();
    bool compressedImage = this->get_parameter("compressedImage").as_bool();
    imu_tol_ = this->get_parameter("imu_tolerance_sec").as_double();
    max_time_diff_ = this->get_parameter("max_allowed_time_diff_sec").as_double();
    int imu_qos_depth = this->get_parameter("imu_qos_depth").as_int();

    // ------------------------------------------------------------
    // IMU Subscriber: must match RealSense (BEST_EFFORT). Large depth for bursty IMU.
    // ------------------------------------------------------------
    auto imu_qos = rclcpp::SensorDataQoS().best_effort().keep_last(imu_qos_depth);

    imu_subscriber_ = this->create_subscription<sensor_msgs::msg::Imu>(
        imuTopic, imu_qos,
        std::bind(&OrbSlam3MonoIMU::GrabImu, this, std::placeholders::_1));

    // ------------------------------------------------------------
    // Image Subscriber
    // ------------------------------------------------------------
    rclcpp::QoS image_qos(10);
    image_qos.durability_volatile();

    if (reliableImageTransport)
        image_qos.reliable();
    else
        image_qos.best_effort();

    if (compressedImage) {
      compressed_image_subscriber = this->create_subscription<sensor_msgs::msg::CompressedImage>(
          imageTopic, image_qos,
          std::bind(&OrbSlam3MonoIMU::grab_compressed_image, this, std::placeholders::_1));
    } else {
      image_subscriber = this->create_subscription<sensor_msgs::msg::Image>(
          imageTopic, image_qos,
          std::bind(&OrbSlam3MonoIMU::grab_image, this, std::placeholders::_1));
    }

    RCLCPP_INFO(this->get_logger(), "ORB-SLAM3 Mono+IMU node ready.");
  }

  ~OrbSlam3MonoIMU() {
    running_ = false;
  }

  void start() {
    run();
  }

private:
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_subscriber;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr compressed_image_subscriber;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_subscriber_;

  std::atomic<bool> running_;
  double last_frame_timestamp_ = -1.0;
  double imu_tol_ = 0.01;        // seconds
  double max_time_diff_ = 0.5;   // seconds — if IMU/image differ more than this, drop

  std::mutex slam_mutex;         // Protects TrackMonocular and SLAM reset

  // --------------------------------------------------------------------------
  // IMAGE CALLBACKS
  // --------------------------------------------------------------------------

  void grab_image(const sensor_msgs::msg::Image::SharedPtr msg) {
    if (!running_) return;

    try {
      cv_bridge::CvImagePtr cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
      process_image(cv_ptr->image, msg->header.stamp);
    }
    catch(const std::exception &e) {
      RCLCPP_ERROR(this->get_logger(), "Image conversion failed: %s", e.what());
    }
  }

  void grab_compressed_image(const sensor_msgs::msg::CompressedImage::SharedPtr msg) {
    if (!running_) return;

    try {
      cv_bridge::CvImagePtr cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
      process_image(cv_ptr->image, msg->header.stamp);
    }
    catch(const std::exception &e) {
      RCLCPP_ERROR(this->get_logger(), "Compressed image conversion failed: %s", e.what());
    }
  }

  // --------------------------------------------------------------------------
  // IMAGE PROCESSING + IMU FUSION
  // --------------------------------------------------------------------------
  bool isValidImuData(const sensor_msgs::msg::Imu::SharedPtr msg) 
  {
    auto &accel = msg->linear_acceleration;
    if (std::isnan(accel.x) || std::isnan(accel.y) || std::isnan(accel.z) ||
        std::isinf(accel.x) || std::isinf(accel.y) || std::isinf(accel.z)) {
      return false;
    }

    auto &gyro = msg->angular_velocity;
    if (std::isnan(gyro.x) || std::isnan(gyro.y) || std::isnan(gyro.z) ||
        std::isinf(gyro.x) || std::isinf(gyro.y) || std::isinf(gyro.z)) {
      return false;
    }

    const double MAX_ACCEL = 100.0;  // m/s²
    const double MAX_GYRO = 10.0;    // rad/s
    if (std::abs(accel.x) > MAX_ACCEL || std::abs(accel.y) > MAX_ACCEL ||
        std::abs(accel.z) > MAX_ACCEL) return false;
    if (std::abs(gyro.x) > MAX_GYRO || std::abs(gyro.y) > MAX_GYRO ||
        std::abs(gyro.z) > MAX_GYRO) return false;

    return true;
  }

  void process_image(const cv::Mat &image, const rclcpp::Time &timestamp)
  {
      double t_img = timestamp.seconds();
      RCLCPP_INFO(this->get_logger(), "New Image %.9f", t_img);

      std::vector<ORB_SLAM3::IMU::Point> vIMU;

      // Collect IMU measurements up to t_img + imu_tol_ but reject those older than last_frame
      {
          std::lock_guard<std::mutex> lock(mMutexImu);

          // If the wrapper provides vImuMeas, use it. Otherwise adapt.
          for (auto &m : vImuMeas) {
            // Skip IMUs that are older than the last processed image (prevent integrating same IMU twice)
            if (last_frame_timestamp_ > 0 && m.t <= last_frame_timestamp_ - 1e-6) continue;

            // Accept those between (last_frame, t_img + tol]
            if (m.t > last_frame_timestamp_ && m.t <= t_img + imu_tol_) {
              // sanity: drop IMUs far away in time
              if (t_img - m.t > max_time_diff_) {
                RCLCPP_WARN(this->get_logger(), "Dropping IMU too old for this image: dt=%.3f s", t_img - m.t);
                continue;
              }
              vIMU.push_back(m);
            }
          }

          // Remove IMUs up to t_img + tolerance (they have been consumed)
          auto it = std::remove_if(vImuMeas.begin(), vImuMeas.end(),
                [&](const auto &m){ return m.t <= t_img + imu_tol_; });
          vImuMeas.erase(it, vImuMeas.end());
      }

      if (vIMU.empty()) {
          // **Do not** synthesize a zero IMU. That leads to huge preintegration errors when timestamps mismatch.
          RCLCPP_ERROR(this->get_logger(), "No IMU measurements available for image @ %.9f — skipping frame.", t_img);
          // Optionally publish a diagnostic counter here
          return;
      }

      // ----------------------------------------------------------
      // Run SLAM tracking safely (thread-safe against map resets)
      // ----------------------------------------------------------
      Sophus::SE3f Tcw;
      try {
        std::lock_guard<std::mutex> lock(slam_mutex);
        Tcw = pSLAM->TrackMonocular(image, t_img, vIMU);
      } catch (const std::exception &e) {
        RCLCPP_ERROR(this->get_logger(), "TrackMonocular threw: %s", e.what());
        return;
      }

      // publish camera pose if available
      try {
        publishRosVizTopics->publish_camera_pose(Tcw.inverse(), rclcpp::Time(t_img));
      } catch (...) {
        // ignore publish errors
      }

      last_frame_timestamp_ = t_img;
      newFrameProcessed = true;
  }

  // --------------------------------------------------------------------------
  // IMU CALLBACK
  // --------------------------------------------------------------------------

  void GrabImu(const sensor_msgs::msg::Imu::SharedPtr msg) {
    if (!running_) return;

    // Basic sanitization
    if (!isValidImuData(msg)) {
      RCLCPP_WARN(this->get_logger(), "Invalid IMU data detected, skipping");
      return;
    }

    // double t = msg->header.stamp.seconds();
    double t = rclcpp::Time(msg->header.stamp).seconds();


    // If IMU is massively older than last image, drop it rather than buffering forever
    if (last_frame_timestamp_ > 0 && (last_frame_timestamp_ - t) > max_time_diff_) {
      RCLCPP_WARN(this->get_logger(), "Dropping old IMU sample dt=%.3f s (last_frame=%.3f, imu=%.3f)",
                  last_frame_timestamp_ - t, last_frame_timestamp_, t);
      return;
    }

    // Let the base wrapper process the message (this usually pushes to vImuMeas)
    OrbSlam3IMUWrapper::GrabImu(msg);
  }
};

// ===========================================================================
// MAIN
// ===========================================================================

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);

  auto node = std::make_shared<OrbSlam3MonoIMU>();
  node->start();

  // Multi-threaded executor → image & IMU callbacks run concurrently
  rclcpp::executors::MultiThreadedExecutor exec;
  exec.add_node(node);
  exec.spin();

  rclcpp::shutdown();
  return 0;
}
