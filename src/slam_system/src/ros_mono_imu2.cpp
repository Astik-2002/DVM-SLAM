// orb_slam3_ros2_mono_imu_separate.cpp
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/executors/multi_threaded_executor.hpp>

#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>

#include "orb_slam3_mono_imu.h"
#include <mutex>
#include <thread>
#include <queue>
#include <vector>
#include <atomic>
#include <chrono>

using std::placeholders::_1;

/********************************************
 *  Minimal replacement for rs2_vector
 ********************************************/
struct Vec3f {
    float x, y, z;
    Vec3f(float x_=0, float y_=0, float z_=0) : x(x_), y(y_), z(z_) {}
};

class OrbSlam3Ros2MonoIMU : public OrbSlam3IMUWrapper {
public:
    OrbSlam3Ros2MonoIMU()
      : OrbSlam3IMUWrapper("orb_slam3_mono_imu", ORB_SLAM3::System::IMU_MONOCULAR)
    {
        declare_parameter<std::string>("imageTopic", "/camera/camera/color/image_raw");
        declare_parameter<bool>("compressedImage", false);
        declare_parameter<std::string>("gyroTopic", "/camera/camera/gyro/sample");
        declare_parameter<std::string>("accelTopic", "/camera/camera/accel/sample");

        img_topic_ = get_parameter("imageTopic").as_string();
        bool use_compressed = get_parameter("compressedImage").as_bool();
        gyro_topic_ = get_parameter("gyroTopic").as_string();
        accel_topic_ = get_parameter("accelTopic").as_string();

        auto img_qos = rclcpp::SensorDataQoS().best_effort();
        auto imu_qos = rclcpp::SensorDataQoS().best_effort().keep_last(5000);

        if (use_compressed) {
            sub_imgc_ = create_subscription<sensor_msgs::msg::CompressedImage>(
                img_topic_, img_qos,
                std::bind(&OrbSlam3Ros2MonoIMU::GrabCompressedImage, this, _1));
        } else {
            sub_img_ = create_subscription<sensor_msgs::msg::Image>(
                img_topic_, img_qos,
                std::bind(&OrbSlam3Ros2MonoIMU::GrabImage, this, _1));
        }

        sub_gyro_ = create_subscription<sensor_msgs::msg::Imu>(
            gyro_topic_, imu_qos,
            std::bind(&OrbSlam3Ros2MonoIMU::GrabGyro, this, _1));

        sub_accel_ = create_subscription<sensor_msgs::msg::Imu>(
            accel_topic_, imu_qos,
            std::bind(&OrbSlam3Ros2MonoIMU::GrabAccel, this, _1));

        running_.store(true);
        sync_thread_ = std::thread(&OrbSlam3Ros2MonoIMU::SyncThread, this);

        RCLCPP_INFO(get_logger(), "OrbSlam3MonoIMU node started (RealSense-free).");
    }

    ~OrbSlam3Ros2MonoIMU() override {
        running_.store(false);
        if (sync_thread_.joinable()) sync_thread_.join();
    }

private:
    /**********************
     * Topic names
     **********************/
    std::string img_topic_;
    std::string gyro_topic_;
    std::string accel_topic_;

    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_img_;
    rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr sub_imgc_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_gyro_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_accel_;

    /**********************
     * Image queues
     **********************/
    std::mutex m_img_;
    std::queue<sensor_msgs::msg::Image::SharedPtr> img_queue_;
    std::queue<sensor_msgs::msg::CompressedImage::SharedPtr> imgc_queue_;

    void GrabImage(const sensor_msgs::msg::Image::SharedPtr msg) {
        std::scoped_lock lk(m_img_);
        img_queue_.push(msg);
    }
    void GrabCompressedImage(const sensor_msgs::msg::CompressedImage::SharedPtr msg) {
        std::scoped_lock lk(m_img_);
        imgc_queue_.push(msg);
    }

    /**********************
     * IMU sync buffers
     **********************/
    std::mutex imu_mutex_;

    std::vector<Vec3f> v_gyro_data_;
    std::vector<double> v_gyro_ts_;

    double prev_accel_ts_ = 0.0;
    Vec3f prev_accel_data_{};

    double curr_accel_ts_ = 0.0;
    Vec3f curr_accel_data_{};
    bool have_prev_accel_ = false;

    std::vector<Vec3f> v_accel_sync_;
    std::vector<double> v_accel_sync_ts_;

    /**********************
     * Conversions
     **********************/
    inline Vec3f toAccel(const sensor_msgs::msg::Imu::SharedPtr &m) {
        return Vec3f(
            m->linear_acceleration.x,
            m->linear_acceleration.y,
            m->linear_acceleration.z
        );
    }
    inline Vec3f toGyro(const sensor_msgs::msg::Imu::SharedPtr &m) {
        return Vec3f(
            m->angular_velocity.x,
            m->angular_velocity.y,
            m->angular_velocity.z
        );
    }

    /**********************
     * Linear interpolation
     **********************/
    Vec3f interpolateAccel(double t, const Vec3f &curr, double tc,
                                      const Vec3f &prev, double tp)
    {
        if (tp <= 0) return curr;
        if (t <= tp) return prev;
        if (t >= tc) return curr;

        double f = (t - tp) / (tc - tp);
        return Vec3f(
            prev.x + f * (curr.x - prev.x),
            prev.y + f * (curr.y - prev.y),
            prev.z + f * (curr.z - prev.z)
        );
    }

    /**********************
     * IMU callbacks
     **********************/
    void GrabGyro(const sensor_msgs::msg::Imu::SharedPtr msg) {
        double t = rclcpp::Time(msg->header.stamp).seconds();
        Vec3f g = toGyro(msg);

        std::scoped_lock lk(imu_mutex_);
        v_gyro_data_.push_back(g);
        v_gyro_ts_.push_back(t);

        while (v_gyro_ts_.size() > v_accel_sync_ts_.size()) {
            double target_t = v_gyro_ts_[v_accel_sync_ts_.size()];
            Vec3f interp = interpolateAccel(target_t, curr_accel_data_, curr_accel_ts_,
                                            prev_accel_data_, prev_accel_ts_);
            v_accel_sync_.push_back(interp);
            v_accel_sync_ts_.push_back(target_t);
        }
    }

    void GrabAccel(const sensor_msgs::msg::Imu::SharedPtr msg) {
        double t = rclcpp::Time(msg->header.stamp).seconds();
        Vec3f a = toAccel(msg);

        std::scoped_lock lk(imu_mutex_);

        if (curr_accel_ts_ > 0) {
            prev_accel_ts_ = curr_accel_ts_;
            prev_accel_data_ = curr_accel_data_;
            have_prev_accel_ = true;
        }
        curr_accel_ts_ = t;
        curr_accel_data_ = a;

        while (v_gyro_ts_.size() > v_accel_sync_ts_.size()) {
            double target_t = v_gyro_ts_[v_accel_sync_ts_.size()];
            Vec3f interp = interpolateAccel(target_t, curr_accel_data_, curr_accel_ts_,
                                            prev_accel_data_, prev_accel_ts_);
            v_accel_sync_.push_back(interp);
            v_accel_sync_ts_.push_back(target_t);
        }
    }

    /**********************
     * Sync thread
     **********************/
    std::atomic<bool> running_{false};
    std::thread sync_thread_;

    void SyncThread() {
        rclcpp::WallRate rate(1000);

        while (rclcpp::ok() && running_.load()) {

            sensor_msgs::msg::Image::SharedPtr img_msg = nullptr;
            sensor_msgs::msg::CompressedImage::SharedPtr imgc_msg = nullptr;

            {
                std::scoped_lock lk(m_img_);
                if (!img_queue_.empty()) { img_msg = img_queue_.front(); img_queue_.pop(); }
                else if (!imgc_queue_.empty()) { imgc_msg = imgc_queue_.front(); imgc_queue_.pop(); }
            }

            if (!img_msg && !imgc_msg) { rate.sleep(); continue; }

            /********** Convert image **********/
            double t_img = 0;
            cv::Mat cv_img;
            try {
                if (img_msg) {
                    t_img = rclcpp::Time(img_msg->header.stamp).seconds();
                    cv_img = cv_bridge::toCvCopy(img_msg, "rgb8")->image;
                } else {
                    t_img = rclcpp::Time(imgc_msg->header.stamp).seconds();
                    cv_img = cv_bridge::toCvCopy(imgc_msg, "rgb8")->image;
                }
            } catch (...) { continue; }

            /********** Wait for enough IMU **********/
            {
                std::scoped_lock lk(imu_mutex_);
                if (v_gyro_ts_.empty() || v_accel_sync_ts_.empty() ||
                    v_gyro_ts_.back() < t_img)
                {
                    rate.sleep();
                    continue;
                }
            }

            /********** Extract IMU batch **********/
            std::vector<Vec3f> g_batch, a_batch;
            std::vector<double> ts_batch;

            {
                std::scoped_lock lk(imu_mutex_);

                size_t upto = 0;
                while (upto < v_gyro_ts_.size() && v_gyro_ts_[upto] <= t_img) ++upto;

                if (upto == 0) continue;

                g_batch.assign(v_gyro_data_.begin(), v_gyro_data_.begin() + upto);
                ts_batch.assign(v_gyro_ts_.begin(), v_gyro_ts_.begin() + upto);
                a_batch.assign(v_accel_sync_.begin(), v_accel_sync_.begin() + upto);

                v_gyro_data_.erase(v_gyro_data_.begin(), v_gyro_data_.begin() + upto);
                v_gyro_ts_.erase(v_gyro_ts_.begin(), v_gyro_ts_.begin() + upto);
                v_accel_sync_.erase(v_accel_sync_.begin(), v_accel_sync_.begin() + upto);
                v_accel_sync_ts_.erase(v_accel_sync_ts_.begin(), v_accel_sync_ts_.begin() + upto);
            }

            if (g_batch.empty()) continue;

            /********** Convert to ORB-SLAM3 format **********/
            std::vector<ORB_SLAM3::IMU::Point> vImu;
            for (size_t i = 0; i < g_batch.size(); i++) {
                vImu.emplace_back(
                    a_batch[i].x, a_batch[i].y, a_batch[i].z,
                    g_batch[i].x, g_batch[i].y, g_batch[i].z,
                    ts_batch[i]
                );
            }

            /********** Call SLAM **********/
            try {
                Sophus::SE3f Tcw = pSLAM->TrackMonocular(cv_img, t_img, vImu);
                publishRosVizTopics->publish_camera_pose(
                    Tcw.inverse(), rclcpp::Time(t_img));
            } catch (...) {}
        }
    }
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<OrbSlam3Ros2MonoIMU>();

    rclcpp::executors::MultiThreadedExecutor exec;
    exec.add_node(node);
    exec.spin();

    rclcpp::shutdown();
    return 0;
}
