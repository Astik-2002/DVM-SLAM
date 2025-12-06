#include <rclcpp/rclcpp.hpp>
#include <rclcpp/executors/multi_threaded_executor.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>

#include "orb_slam3_mono_imu.h"   // Your wrapper
#include <mutex>
#include <queue>
#include <thread>

using std::placeholders::_1;

class ImuBuffer {
public:
    std::mutex m;
    std::queue<ORB_SLAM3::IMU::Point> q;

    void push(const ORB_SLAM3::IMU::Point &p) {
        std::scoped_lock lock(m);
        q.push(p);
    }

    bool empty() {
        std::scoped_lock lock(m);
        return q.empty();
    }

    double latest_time() {
        std::scoped_lock lock(m);
        if (q.empty()) return -1;
        return q.back().t;
    }

    // Pop all IMUs up to time t
    std::vector<ORB_SLAM3::IMU::Point> pop_until(double t) {
        std::scoped_lock lock(m);
        std::vector<ORB_SLAM3::IMU::Point> out;

        while (!q.empty() && q.front().t <= t) {
            out.push_back(q.front());
            q.pop();
        }
        return out;
    }
};


class OrbSlam3Ros2MonoIMU : public OrbSlam3IMUWrapper {

public:
    OrbSlam3Ros2MonoIMU()
      : OrbSlam3IMUWrapper("orb_slam3_mono_imu", ORB_SLAM3::System::IMU_MONOCULAR)
    {
        // Parameters
        declare_parameter("imageTopic", "/camera/camera/color/image_raw");
        declare_parameter("compressedImage", false);
        declare_parameter("imuTopic", "/camera/camera/imu");

        std::string img_topic = get_parameter("imageTopic").as_string();
        std::string imu_topic = get_parameter("imuTopic").as_string();
        bool use_compressed = get_parameter("compressedImage").as_bool();

        // Subscribers
        auto img_qos = rclcpp::SensorDataQoS().best_effort();
        auto imu_qos = rclcpp::SensorDataQoS().best_effort().keep_last(2000);

        if (use_compressed) {
            sub_img_compressed_ = create_subscription<sensor_msgs::msg::CompressedImage>(
                img_topic, img_qos,
                std::bind(&OrbSlam3Ros2MonoIMU::GrabCompressedImage, this, _1));
        } else {
            sub_img_ = create_subscription<sensor_msgs::msg::Image>(
                img_topic, img_qos,
                std::bind(&OrbSlam3Ros2MonoIMU::GrabImage, this, _1));
        }

        sub_imu_ = create_subscription<sensor_msgs::msg::Imu>(
            imu_topic, imu_qos,
            std::bind(&OrbSlam3Ros2MonoIMU::GrabImuRos2, this, _1));

        RCLCPP_INFO(get_logger(), "Sync thread starting...");
        sync_thread_ = std::thread(&OrbSlam3Ros2MonoIMU::SyncThread, this);
    }


    ~OrbSlam3Ros2MonoIMU() {
        running_ = false;
        if (sync_thread_.joinable())
            sync_thread_.join();
    }

private:

    //------------------------------------------------------------------
    // IMAGE BUFFERS
    //------------------------------------------------------------------
    std::mutex m_img;
    std::queue<sensor_msgs::msg::Image::SharedPtr> img_queue_;
    std::queue<sensor_msgs::msg::CompressedImage::SharedPtr> imgc_queue_;

    //------------------------------------------------------------------
    // IMU BUFFER
    //------------------------------------------------------------------
    ImuBuffer imu_buf_;

    //------------------------------------------------------------------
    // SUBSCRIBERS
    //------------------------------------------------------------------
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_img_;
    rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr sub_img_compressed_;
    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr sub_imu_;

    //------------------------------------------------------------------
    // SYNC THREAD
    //------------------------------------------------------------------
    std::atomic<bool> running_{true};
    std::thread sync_thread_;


    // ---------------------------------------------------------------------
    // IMAGE CALLBACKS
    // ---------------------------------------------------------------------
    void GrabImage(const sensor_msgs::msg::Image::SharedPtr msg) {
        std::scoped_lock lock(m_img);
        img_queue_.push(msg);
    }

    void GrabCompressedImage(const sensor_msgs::msg::CompressedImage::SharedPtr msg) {
        std::scoped_lock lock(m_img);
        imgc_queue_.push(msg);
    }


    // ---------------------------------------------------------------------
    // IMU CALLBACK (only enqueues and converts)
    // ---------------------------------------------------------------------
    void GrabImuRos2(const sensor_msgs::msg::Imu::SharedPtr msg)
    {
        ORB_SLAM3::IMU::Point imu = ConvertImuMsg(msg);
        imu_buf_.push(imu);
    }
    // ---------------------------------------------------------------------
    // THE SYNC THREAD (equivalent to ROS1 SyncWithImu)
    // ---------------------------------------------------------------------
    void SyncThread()
    {
        rclcpp::WallRate rate(1000); // 1 kHz loop

        while (rclcpp::ok() && running_) {

            sensor_msgs::msg::Image::SharedPtr img_msg = nullptr;
            sensor_msgs::msg::CompressedImage::SharedPtr imgc_msg = nullptr;

            // ------------------------------
            // Get next image (if available)
            // ------------------------------
            {
                std::scoped_lock lock(m_img);
                if (!img_queue_.empty()) {
                    img_msg = img_queue_.front();
                    img_queue_.pop();
                } else if (!imgc_queue_.empty()) {
                    imgc_msg = imgc_queue_.front();
                    imgc_queue_.pop();
                }
            }

            if (!img_msg && !imgc_msg) {
                rate.sleep();
                continue;
            }

            double t_img;
            cv::Mat image;

            if (img_msg) {
                t_img = rclcpp::Time(img_msg->header.stamp).seconds();
                image = cv_bridge::toCvCopy(img_msg, "rgb8")->image;
            } else {
                t_img = rclcpp::Time(imgc_msg->header.stamp).seconds();
                image = cv_bridge::toCvCopy(imgc_msg, "rgb8")->image;
            }

            // Wait until we have IMU newer than this image
            // if (imu_buf_.latest_time() < t_img) {
            //     continue; // spin more
            // }
            if (imu_buf_.empty()) 
            {
                rate.sleep();
                continue;
            }

            if (imu_buf_.latest_time() < t_img) {
                // wait for IMUs
                rate.sleep();
                continue;
            }


            //-------------------------------------------------------
            // Get all IMUs up to t_img
            //-------------------------------------------------------
            std::vector<ORB_SLAM3::IMU::Point> vIMU = imu_buf_.pop_until(t_img);

            if (vIMU.empty()) {
                RCLCPP_WARN(get_logger(), "Empty IMU vector for image — unexpected");
                continue;
            }

            //-------------------------------------------------------
            // Run SLAM
            //-------------------------------------------------------
            Sophus::SE3f Tcw;
            try {

                // --- diagnostics before calling TrackMonocular ---
                if (vIMU.empty()) {
                    RCLCPP_WARN(get_logger(), "vIMU unexpectedly empty before TrackMonocular");
                    continue;
                }

                // Basic stats
                double t_first = vIMU.front().t;
                double t_last  = vIMU.back().t;
                int imu_count = (int)vIMU.size();

                double dt_sum = 0.0;
                double dt_max = 0.0;
                double dt_min = 1e9;
                double prev_t = vIMU.front().t;
                double accel_norm_sum = 0.0;
                double gyro_norm_sum = 0.0;
                bool negative_dt = false;

                for (size_t i = 1; i < vIMU.size(); ++i) {
                    double dt = vIMU[i].t - prev_t;
                    dt_sum += dt;
                    dt_max = std::max(dt_max, dt);
                    dt_min = std::min(dt_min, dt);
                    if (dt < 0) negative_dt = true;
                    prev_t = vIMU[i].t;
                }
                double dt_mean = (imu_count > 1) ? dt_sum / (imu_count - 1) : 0.0;

                for (auto &p : vIMU) {
                    Eigen::Vector3f a(p.a[0], p.a[1], p.a[2]);
                    Eigen::Vector3f w(p.w[0], p.w[1], p.w[2]);
                    accel_norm_sum += a.norm();
                    gyro_norm_sum  += w.norm();
                }
                double accel_mean = accel_norm_sum / imu_count;
                double gyro_mean  = gyro_norm_sum / imu_count;

                RCLCPP_INFO(get_logger(),
                    "Calling TrackMonocular: img_t=%.6f  imu_count=%d  imu_t_first=%.6f imu_t_last=%.6f dt_mean=%.6f dt_max=%.6f dt_min=%.6f accel_mean=%.3f gyro_mean=%.3f neg_dt=%d",
                    t_img, imu_count, t_first, t_last, dt_mean, dt_max, dt_min, accel_mean, gyro_mean, negative_dt ? 1 : 0
                );

                // Quick sanity checks and defensive guards
                if (negative_dt) {
                    RCLCPP_ERROR(get_logger(), "Detected negative dt in IMU stream — dropping this image.");
                    continue;
                }
                // too sparse IMU sampling (e.g. >0.01 s = 100 Hz) or single sample
                if (dt_max > 0.02 || imu_count < 3) {
                    RCLCPP_WARN(get_logger(), "IMU sampling sparse or too few samples (imu_count=%d dt_max=%.4f). Waiting for more IMU.", imu_count, dt_max);
                    // Option: push vIMU back? for now, wait more IMU
                    continue;
                }
                // accelerometer magnitude check (g ~ 9.81)
                if (accel_mean < 1.0 || accel_mean > 30.0) {
                    RCLCPP_WARN(get_logger(), "Unusual accel magnitude (%.2f). Check units (m/s^2 vs g) and sensor bias.", accel_mean);
                }
                // gyro check (rad/s)
                if (gyro_mean > 50.0) {
                    RCLCPP_WARN(get_logger(), "Large gyro mean (%.2f rad/s). Check units or spikes.", gyro_mean);
                }

                Tcw = pSLAM->TrackMonocular(image, t_img, vIMU);
            } catch (...) {
                RCLCPP_ERROR(get_logger(), "Exception in TrackMonocular()");
                continue;
            }

            // Example pose publishing (if wrapper provides it)
            try {
                publishRosVizTopics->publish_camera_pose(Tcw.inverse(),
                    rclcpp::Time(t_img));
            } catch (...) {}
        }
    }
};




// ---------------------------------------------------------------------
// MAIN
// ---------------------------------------------------------------------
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
