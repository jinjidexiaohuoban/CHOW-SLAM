/*
 * This file is part of CHOW-SLAM.
 *
 * It interfaces with modified ORB-SLAM2 code. ORB-SLAM2 copyright notices
 * and GPLv3 terms are retained in ../ORB_SLAM2/.
 *
 * Copyright (C) 2026 Wenxuan Ji et al.
 * CHOW-SLAM is distributed under the GNU General Public License v3.0 or later.
 */

#include <iostream>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <limits>
#include <mutex>
#include <memory>

// ORB-SLAM2 System header
#include "../ORB_SLAM2/include/System.h"

namespace py = pybind11;

/**
 * ORB-SLAM2前端位姿估计器 - 完整版本
 * 直接封装ORB-SLAM2的System类，使用其TrackRGBD功能
 */
class ORBFrontendPoseEstimator {
public:
    ORBFrontendPoseEstimator(const std::string& vocab_path, 
                             const std::string& settings_path,
                             int sensor_type = 2)  // 2 for RGBD
        : frame_count_(0),
          last_pose_(cv::Mat::eye(4, 4, CV_32F)),
          sensor_type_(sensor_type),
          is_initialized_(false),
          last_tracking_ok_(false),
          last_tracking_state_(0),
          initial_pose_set_(false),
          is_shutdown_(false) {
        
        std::cout << "=== Initializing ORB-SLAM2 System ===" << std::endl;
        std::cout << "Vocabulary: " << vocab_path << std::endl;
        std::cout << "Settings: " << settings_path << std::endl;
        
        try {
            // 确定传感器类型
            ORB_SLAM2::System::eSensor orb_sensor;
            if (sensor_type == 0) {
                orb_sensor = ORB_SLAM2::System::MONOCULAR;
                std::cout << "Sensor type: MONOCULAR" << std::endl;
            } else if (sensor_type == 1) {
                orb_sensor = ORB_SLAM2::System::STEREO;
                std::cout << "Sensor type: STEREO" << std::endl;
            } else {
                orb_sensor = ORB_SLAM2::System::RGBD;
                std::cout << "Sensor type: RGBD" << std::endl;
            }
            
            // 创建ORB-SLAM2 System (不使用可视化)
            orb_slam_system_ = new ORB_SLAM2::System(
                vocab_path, 
                settings_path, 
                orb_sensor, 
                false  // 不使用viewer
            );
            
            std::cout << "✅ ORB-SLAM2 System initialized successfully!" << std::endl;
            
        } catch (const std::exception& e) {
            std::cerr << "❌ Failed to initialize ORB-SLAM2: " << e.what() << std::endl;
            throw;
        }
    }
    
    ~ORBFrontendPoseEstimator() {
        if (orb_slam_system_) {
            std::cout << "Shutting down ORB-SLAM2..." << std::endl;
            shutdown_system();
            delete orb_slam_system_;
            orb_slam_system_ = nullptr;
        }
    }
    
    /**
     * 设置初始位姿 - 在第一帧处理前调用
     */
    void set_initial_pose(py::array_t<float> initial_pose_array) {
        cv::Mat initial_pose = numpy_to_mat_pose(initial_pose_array);
        initial_pose_ = initial_pose.clone();
        initial_pose_set_ = true;
        
        // 调用ORB-SLAM2的SetInitialPose方法
        orb_slam_system_->SetInitialPose(initial_pose);
        
        std::cout << "🔧 设置初始位姿:" << std::endl;
        std::cout << "   位置: [" << initial_pose.at<float>(0,3) << ", " 
                  << initial_pose.at<float>(1,3) << ", " 
                  << initial_pose.at<float>(2,3) << "]" << std::endl;
    }
    
    /**
     * 估计当前帧的绝对位姿
     * 使用ORB-SLAM2的TrackRGBD函数
     */
    py::array_t<float> estimate_pose(py::array_t<uint8_t> rgb_image,
                                      py::array_t<float> depth_image,
                                      double timestamp) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        // 转换numpy数组到cv::Mat
        cv::Mat rgb = numpy_to_mat_rgb(rgb_image);
        cv::Mat depth = numpy_to_mat_depth(depth_image);
        
        // 调试：检查深度值范围
        double minVal, maxVal;
        cv::minMaxLoc(depth, &minVal, &maxVal);
        if (frame_count_ < 2) {
            std::cout << "Frame " << frame_count_  << " depth range: [" << minVal << ", " << maxVal << "]" << std::endl;
        }
        
        frame_count_++;
        
        try {
            // 调用ORB-SLAM2的TrackRGBD
            // 返回的是Tcw (world to camera的变换矩阵)
            cv::Mat Tcw = orb_slam_system_->TrackRGBD(rgb, depth, timestamp);
	            
            if (Tcw.empty()) {
                last_tracking_state_ = orb_slam_system_->GetTrackingState();
                last_tracking_ok_ = false;
                std::cout << "Frame " << frame_count_ << ": Tracking LOST, invalid absolute pose" << std::endl;
                return mat_to_numpy(invalid_pose());
            }

            last_tracking_state_ = orb_slam_system_->GetTrackingState();
            // ORB_SLAM2::Tracking::LOST is 3 in include/Tracking.h.
            if (last_tracking_state_ == 3) {
                last_tracking_ok_ = false;
                std::cout << "Frame " << frame_count_ << ": Tracking state LOST, invalid absolute pose" << std::endl;
                return mat_to_numpy(invalid_pose());
            }
            last_tracking_ok_ = true;
	            
            // ORB-SLAM2 returns Tcw (world -> camera); expose Twc (camera -> world).
            cv::Mat Twc = tcw_to_twc(Tcw);
            
            // 保存位姿
            last_pose_ = Twc.clone();
            
            if (!is_initialized_ && frame_count_ >= 2) {
                is_initialized_ = true;
                std::cout << "✅ ORB-SLAM2 initialized after " << frame_count_ << " frames" << std::endl;
            }
            
            return mat_to_numpy(Twc);
            
        } catch (const std::exception& e) {
            std::cerr << "Error in estimate_pose: " << e.what() << std::endl;
            last_tracking_ok_ = false;
            last_tracking_state_ = 3;
            return mat_to_numpy(invalid_pose());
        }
    }
    
    /**
     * 估计相对位姿 - 使用ORB-SLAM2内部的mVelocity
     */
    py::array_t<float> estimate_relative_pose(py::array_t<uint8_t> rgb_image,
                                               py::array_t<float> depth_image,
                                               double timestamp) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        // 转换numpy数组到cv::Mat
        cv::Mat rgb = numpy_to_mat_rgb(rgb_image);
        cv::Mat depth = numpy_to_mat_depth(depth_image);
        
        frame_count_++;
        
        try {
            // 调用ORB-SLAM2的TrackRGBD
            cv::Mat Tcw = orb_slam_system_->TrackRGBD(rgb, depth, timestamp);
	            
            if (Tcw.empty()) {
                last_tracking_state_ = orb_slam_system_->GetTrackingState();
                last_tracking_ok_ = false;
                std::cout << "Frame " << frame_count_ << ": Tracking LOST, invalid relative pose" << std::endl;
                return mat_to_numpy(invalid_pose());
            }
	            
            // Avoid returning a stale velocity after ORB-SLAM2 has entered LOST.
            // ORB_SLAM2::Tracking::LOST is 3 in include/Tracking.h.
            const int tracking_state = orb_slam_system_->GetTrackingState();
            last_tracking_state_ = tracking_state;
            if (tracking_state == 3) {
                last_tracking_ok_ = false;
                std::cout << "Frame " << frame_count_ << ": Tracking LOST, invalid relative pose" << std::endl;
                return mat_to_numpy(invalid_pose());
            }
            last_tracking_ok_ = true;

            // Keep the absolute pose cache in sync for diagnostics/fallbacks.
            last_pose_ = tcw_to_twc(Tcw);

            // ORB-SLAM2 stores the motion model as:
            //   mVelocity = Tcw_current * Twc_last = T_current_last.
            // For a camera-to-world chain we need:
            //   Twc_current = Twc_last * inverse(mVelocity).
            cv::Mat velocity = orb_slam_system_->GetVelocity();
            
            if (velocity.empty()) {
                // 第一帧或速度未初始化，返回单位矩阵
                if (frame_count_ <= 2) {
                    std::cout << "Frame " << frame_count_ << ": Velocity not initialized yet" << std::endl;
                }
                return mat_to_numpy(cv::Mat::eye(4, 4, CV_32F));
            }
            
            cv::Mat relative_Twc = tcw_to_twc(velocity);
            
            if (!is_initialized_ && frame_count_ >= 2) {
                is_initialized_ = true;
                std::cout << "✅ ORB-SLAM2 initialized, using mVelocity for relative pose" << std::endl;
            }
            
            return mat_to_numpy(relative_Twc);
            
        } catch (const std::exception& e) {
            std::cerr << "Error in estimate_relative_pose: " << e.what() << std::endl;
            last_tracking_ok_ = false;
            last_tracking_state_ = 3;
            return mat_to_numpy(invalid_pose());
        }
    }
    
    /**
     * 获取初始化状态
     */
    int get_init_state() const {
        if (!is_initialized_) {
            return 0;  // NOT_INITIALIZED
        }
        return 2;  // INITIALIZED
    }

    int get_tracking_state() const {
        return last_tracking_state_;
    }

    bool last_tracking_ok() const {
        return last_tracking_ok_;
    }

    py::array_t<float> get_last_pose() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!last_tracking_ok_ || last_pose_.empty()) {
            return mat_to_numpy(invalid_pose());
        }
        return mat_to_numpy(last_pose_);
    }

    /**
     * 重置系统
     */
    void reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (orb_slam_system_) {
            orb_slam_system_->Reset();
        }
        frame_count_ = 0;
        last_pose_ = cv::Mat::eye(4, 4, CV_32F);
        is_initialized_ = false;
        last_tracking_ok_ = false;
        last_tracking_state_ = 0;
        std::cout << "ORB-SLAM2 Frontend reset" << std::endl;
    }

private:
    void shutdown_system() {
        if (orb_slam_system_ != nullptr && !is_shutdown_) {
            orb_slam_system_->Shutdown();
            is_shutdown_ = true;
        }
    }

    cv::Mat invalid_pose() const {
        cv::Mat pose(4, 4, CV_32F);
        pose.setTo(std::numeric_limits<float>::quiet_NaN());
        return pose;
    }

    cv::Mat tcw_to_twc(const cv::Mat& Tcw) const {
        cv::Mat Twc = cv::Mat::eye(4, 4, CV_32F);

        cv::Mat Rcw = Tcw.rowRange(0,3).colRange(0,3);
        cv::Mat tcw = Tcw.rowRange(0,3).col(3);

        cv::Mat Rwc = Rcw.t();
        cv::Mat twc = -Rwc * tcw;

        Rwc.copyTo(Twc.rowRange(0,3).colRange(0,3));
        twc.copyTo(Twc.rowRange(0,3).col(3));

        return Twc;
    }

    // 辅助函数：numpy -> cv::Mat (RGB)
    cv::Mat numpy_to_mat_rgb(py::array_t<uint8_t> array) {
        py::buffer_info buf = array.request();
        if (buf.ndim != 3) {
            throw std::runtime_error("RGB image must be 3D array");
        }
        
        int rows = buf.shape[0];
        int cols = buf.shape[1];
        
        cv::Mat mat(rows, cols, CV_8UC3, (uint8_t*)buf.ptr);
        return mat.clone();
    }
    
    // 辅助函数：numpy -> cv::Mat (Depth)
    cv::Mat numpy_to_mat_depth(py::array_t<float> array) {
        py::buffer_info buf = array.request();
        if (buf.ndim != 2) {
            throw std::runtime_error("Depth image must be 2D array");
        }
        
        int rows = buf.shape[0];
        int cols = buf.shape[1];
        
        cv::Mat mat(rows, cols, CV_32F, (float*)buf.ptr);
        return mat.clone();
    }
    
    // 辅助函数：cv::Mat -> numpy
    py::array_t<float> mat_to_numpy(const cv::Mat& mat) {
        cv::Mat mat_float;
        if (mat.type() != CV_32F) {
            mat.convertTo(mat_float, CV_32F);
        } else {
            mat_float = mat;
        }
        
        auto result = py::array_t<float>({mat_float.rows, mat_float.cols});
        py::buffer_info buf = result.request();
        float* ptr = (float*)buf.ptr;
        
        for (int i = 0; i < mat_float.rows; i++) {
            for (int j = 0; j < mat_float.cols; j++) {
                ptr[i * mat_float.cols + j] = mat_float.at<float>(i, j);
            }
        }
        
        return result;
    }
    
    // 辅助函数：numpy -> cv::Mat (4x4 位姿矩阵)
    cv::Mat numpy_to_mat_pose(py::array_t<float> array) {
        return numpy_to_mat_4x4(array);
    }
    
    // 辅助函数：numpy -> cv::Mat (4x4)
    cv::Mat numpy_to_mat_4x4(py::array_t<float> array) {
        py::buffer_info buf = array.request();
        float* ptr = (float*)buf.ptr;
        
        cv::Mat mat = cv::Mat::eye(4, 4, CV_32F);
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                mat.at<float>(i, j) = ptr[i * 4 + j];
            }
        }
        return mat;
    }
    
    // 成员变量
    ORB_SLAM2::System* orb_slam_system_;
    int frame_count_;
    cv::Mat last_pose_;
    int sensor_type_;
    bool is_initialized_;
    bool last_tracking_ok_;
    int last_tracking_state_;
    bool initial_pose_set_;
    cv::Mat initial_pose_;
    bool is_shutdown_;
    std::mutex mutex_;
};


// Python绑定
PYBIND11_MODULE(orb_frontend, m) {
    m.doc() = "ORB-SLAM2 Frontend Pose Estimator (Full System Version)";
    
    py::class_<ORBFrontendPoseEstimator>(m, "ORBFrontendPoseEstimator")
        .def(py::init<const std::string&, const std::string&, int>(),
             py::arg("vocab_path"),
             py::arg("settings_path"),
             py::arg("sensor_type") = 2,
             "Initialize ORB-SLAM2 frontend with full system")
        .def("set_initial_pose", &ORBFrontendPoseEstimator::set_initial_pose,
             "Set initial pose for the first frame",
             py::arg("initial_pose"))
        .def("estimate_pose", &ORBFrontendPoseEstimator::estimate_pose,
             "Estimate absolute camera pose using ORB-SLAM2",
             py::arg("rgb_image"),
             py::arg("depth_image"),
             py::arg("timestamp"))
        .def("estimate_relative_pose", &ORBFrontendPoseEstimator::estimate_relative_pose,
             "Estimate relative camera pose between frames",
             py::arg("rgb_image"),
             py::arg("depth_image"),
             py::arg("timestamp"))
        .def("get_init_state", &ORBFrontendPoseEstimator::get_init_state,
             "Get initialization state (0: not init, 2: initialized)")
        .def("get_tracking_state", &ORBFrontendPoseEstimator::get_tracking_state,
             "Get latest ORB-SLAM2 tracking state")
        .def("last_tracking_ok", &ORBFrontendPoseEstimator::last_tracking_ok,
             "Whether the latest TrackRGBD call produced a valid pose")
        .def("get_last_pose", &ORBFrontendPoseEstimator::get_last_pose,
             "Get the latest absolute TrackRGBD Twc pose")
        .def("reset", &ORBFrontendPoseEstimator::reset,
             "Reset the ORB-SLAM2 system");
}
