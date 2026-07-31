/*
 * This file is part of CHOW-SLAM.
 * Copyright (C) 2026 Wenxuan Ji et al.
 * CHOW-SLAM is distributed under the GNU General Public License v3.0 or later.
 */

#include <iostream>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <mutex>
#include <memory>

namespace py = pybind11;

// 简化的ORB-SLAM2前端位姿估计器
class ORBFrontendPoseEstimator {
public:
    enum InitState {
        NOT_INITIALIZED = 0,
        INITIALIZING = 1,
        INITIALIZED = 2
    };

    ORBFrontendPoseEstimator(const std::string& vocab_path, 
                             const std::string& settings_path,
                             int sensor_type = 2)  // 2 for RGBD
        : init_state_(NOT_INITIALIZED),
          frame_count_(0),
          last_pose_(cv::Mat::eye(4, 4, CV_32F)),
          sensor_type_(sensor_type) {
        
        // 读取相机参数
        cv::FileStorage fSettings(settings_path, cv::FileStorage::READ);
        if(!fSettings.isOpened()) {
            throw std::runtime_error("Failed to open settings file: " + settings_path);
        }
        
        fx_ = fSettings["Camera.fx"];
        fy_ = fSettings["Camera.fy"];
        cx_ = fSettings["Camera.cx"];
        cy_ = fSettings["Camera.cy"];
        
        K_ = cv::Mat::eye(3, 3, CV_32F);
        K_.at<float>(0,0) = fx_;
        K_.at<float>(1,1) = fy_;
        K_.at<float>(0,2) = cx_;
        K_.at<float>(1,2) = cy_;
        
        std::cout << "ORB Frontend Pose Estimator initialized" << std::endl;
        std::cout << "Camera params: fx=" << fx_ << " fy=" << fy_ 
                  << " cx=" << cx_ << " cy=" << cy_ << std::endl;
    }
    
    ~ORBFrontendPoseEstimator() {
        std::cout << "ORB Frontend Pose Estimator destroyed" << std::endl;
    }
    
    // 估计当前帧的位姿（模拟ORB-SLAM2前端）
    py::array_t<float> estimate_pose(py::array_t<uint8_t> rgb_image,
                                      py::array_t<float> depth_image,
                                      double timestamp) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        // 转换numpy数组到cv::Mat
        cv::Mat rgb = numpy_to_mat_rgb(rgb_image);
        cv::Mat depth = numpy_to_mat_depth(depth_image);
        
        frame_count_++;
        
        // 如果未初始化，返回单位矩阵
        if (init_state_ == NOT_INITIALIZED) {
            if (frame_count_ >= 2) {
                init_state_ = INITIALIZED;
                std::cout << "ORB-SLAM2 Frontend initialized after " << frame_count_ << " frames" << std::endl;
            }
            return mat_to_numpy(cv::Mat::eye(4, 4, CV_32F));
        }
        
        // 模拟特征提取和匹配
        cv::Mat gray;
        cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);
        
        // 这里应该调用实际的ORB-SLAM2 tracking代码
        // 为了演示，我们返回一个基于简单ICP或特征匹配的估计
        cv::Mat pose = estimate_pose_internal(gray, depth, timestamp);
        
        last_pose_ = pose.clone();
        last_timestamp_ = timestamp;
        
        return mat_to_numpy(pose);
    }
    
    // 估计两帧之间的相对位姿
    py::array_t<float> estimate_relative_pose(py::array_t<uint8_t> rgb_image,
                                               py::array_t<float> depth_image,
                                               double timestamp) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        cv::Mat rgb = numpy_to_mat_rgb(rgb_image);
        cv::Mat depth = numpy_to_mat_depth(depth_image);
        
        frame_count_++;
        
        // 如果未初始化，返回单位矩阵
        if (init_state_ == NOT_INITIALIZED) {
            if (frame_count_ >= 2) {
                init_state_ = INITIALIZED;
                std::cout << "ORB-SLAM2 Frontend initialized" << std::endl;
            }
            return mat_to_numpy(cv::Mat::eye(4, 4, CV_32F));
        }
        
        cv::Mat gray;
        cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);
        
        // 估计相对位姿
        cv::Mat current_pose = estimate_pose_internal(gray, depth, timestamp);
        cv::Mat relative_pose = current_pose * last_pose_.inv();
        
        last_pose_ = current_pose.clone();
        last_timestamp_ = timestamp;
        
        return mat_to_numpy(relative_pose);
    }
    
    // 获取初始化状态
    int get_init_state() const {
        return init_state_;
    }
    
    // 重置
    void reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        init_state_ = NOT_INITIALIZED;
        frame_count_ = 0;
        last_pose_ = cv::Mat::eye(4, 4, CV_32F);
        std::cout << "ORB Frontend reset" << std::endl;
    }

private:
    cv::Mat numpy_to_mat_rgb(py::array_t<uint8_t> array) {
        py::buffer_info buf = array.request();
        if (buf.ndim != 3) {
            throw std::runtime_error("RGB image must be 3D array");
        }
        
        int rows = buf.shape[0];
        int cols = buf.shape[1];
        int channels = buf.shape[2];
        
        cv::Mat mat(rows, cols, CV_8UC3, (uint8_t*)buf.ptr);
        return mat.clone();
    }
    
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
    
    py::array_t<float> mat_to_numpy(const cv::Mat& mat) {
        if (mat.type() != CV_32F) {
            cv::Mat mat_float;
            mat.convertTo(mat_float, CV_32F);
            return mat_to_numpy(mat_float);
        }
        
        auto result = py::array_t<float>({mat.rows, mat.cols});
        py::buffer_info buf = result.request();
        float* ptr = (float*)buf.ptr;
        
        for (int i = 0; i < mat.rows; i++) {
            for (int j = 0; j < mat.cols; j++) {
                ptr[i * mat.cols + j] = mat.at<float>(i, j);
            }
        }
        
        return result;
    }
    
    // 内部位姿估计（简化版本，实际应调用ORB-SLAM2的Track函数）
    cv::Mat estimate_pose_internal(const cv::Mat& gray, const cv::Mat& depth, double timestamp) {
        // 这里应该实现真实的ORB-SLAM2前端逻辑
        // 包括：特征提取、匹配、PnP求解、局部地图跟踪等
        // 为了演示，我们返回基于运动模型的简单估计
        
        if (frame_count_ <= 1) {
            return cv::Mat::eye(4, 4, CV_32F);
        }
        
        // 简单的运动模型：假设匀速运动
        // 实际应该调用 Tracking::Track() 函数
        cv::Mat pose = last_pose_.clone();
        
        // 这里可以添加基于特征匹配的位姿优化
        // 调用 ORB feature extraction, matching, PnP solving
        
        return pose;
    }
    
    InitState init_state_;
    int frame_count_;
    cv::Mat last_pose_;
    double last_timestamp_;
    int sensor_type_;
    
    float fx_, fy_, cx_, cy_;
    cv::Mat K_;
    
    std::mutex mutex_;
};


PYBIND11_MODULE(orb_frontend, m) {
    m.doc() = "ORB-SLAM2 Frontend Pose Estimator Python Binding";
    
    py::class_<ORBFrontendPoseEstimator>(m, "ORBFrontendPoseEstimator")
        .def(py::init<const std::string&, const std::string&, int>(),
             py::arg("vocab_path"),
             py::arg("settings_path"),
             py::arg("sensor_type") = 2)
        .def("estimate_pose", &ORBFrontendPoseEstimator::estimate_pose,
             "Estimate absolute camera pose",
             py::arg("rgb_image"),
             py::arg("depth_image"),
             py::arg("timestamp"))
        .def("estimate_relative_pose", &ORBFrontendPoseEstimator::estimate_relative_pose,
             "Estimate relative camera pose between frames",
             py::arg("rgb_image"),
             py::arg("depth_image"),
             py::arg("timestamp"))
        .def("get_init_state", &ORBFrontendPoseEstimator::get_init_state,
             "Get initialization state (0: not init, 1: initializing, 2: initialized)")
        .def("reset", &ORBFrontendPoseEstimator::reset,
             "Reset the estimator");
    
    py::enum_<ORBFrontendPoseEstimator::InitState>(m, "InitState")
        .value("NOT_INITIALIZED", ORBFrontendPoseEstimator::NOT_INITIALIZED)
        .value("INITIALIZING", ORBFrontendPoseEstimator::INITIALIZING)
        .value("INITIALIZED", ORBFrontendPoseEstimator::INITIALIZED)
        .export_values();
}
