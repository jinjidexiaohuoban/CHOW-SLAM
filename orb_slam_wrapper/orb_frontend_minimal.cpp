#include <iostream>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/features2d/features2d.hpp>
#include <mutex>
#include <memory>

// ORB-SLAM2 minimal headers - 只包含前端需要的
#include "../ORB_SLAM2/include/Frame.h"
#include "../ORB_SLAM2/include/ORBextractor.h"
#include "../ORB_SLAM2/include/ORBVocabulary.h"
#include "../ORB_SLAM2/Thirdparty/DBoW2/DBoW2/TemplatedVocabulary.h"

namespace py = pybind11;

/**
 * ORB-SLAM2前端位姿估计器 - 最小化版本
 * 只使用ORB特征提取和匹配，不依赖完整的System类
 */
class ORBFrontendPoseEstimator {
public:
    ORBFrontendPoseEstimator(const std::string& vocab_path, 
                             const std::string& settings_path,
                             int sensor_type = 2)  // 2 for RGBD
        : frame_count_(0),
          last_pose_(cv::Mat::eye(4, 4, CV_32F)),
          sensor_type_(sensor_type),
          is_initialized_(false) {
        
        std::cout << "Initializing ORB Frontend (Minimal Version)..." << std::endl;
        std::cout << "  Settings: " << settings_path << std::endl;
        
        // 读取相机参数
        cv::FileStorage fSettings(settings_path, cv::FileStorage::READ);
        if(!fSettings.isOpened()) {
            throw std::runtime_error("Failed to open settings file: " + settings_path);
        }
        
        float fx = fSettings["Camera.fx"];
        float fy = fSettings["Camera.fy"];
        float cx = fSettings["Camera.cx"];
        float cy = fSettings["Camera.cy"];
        
        K_ = cv::Mat::eye(3, 3, CV_32F);
        K_.at<float>(0,0) = fx;
        K_.at<float>(1,1) = fy;
        K_.at<float>(0,2) = cx;
        K_.at<float>(1,2) = cy;
        
        // 畸变参数
        cv::Mat DistCoef(4,1,CV_32F);
        DistCoef.at<float>(0) = fSettings["Camera.k1"];
        DistCoef.at<float>(1) = fSettings["Camera.k2"];
        DistCoef.at<float>(2) = fSettings["Camera.p1"];
        DistCoef.at<float>(3) = fSettings["Camera.p2"];
        const float k3 = fSettings["Camera.k3"];
        if(k3!=0) {
            DistCoef.resize(5);
            DistCoef.at<float>(4) = k3;
        }
        DistCoef_ = DistCoef.clone();
        
        // ORB提取器参数
        int nFeatures = fSettings["ORBextractor.nFeatures"];
        float fScaleFactor = fSettings["ORBextractor.scaleFactor"];
        int nLevels = fSettings["ORBextractor.nLevels"];
        int fIniThFAST = fSettings["ORBextractor.iniThFAST"];
        int fMinThFAST = fSettings["ORBextractor.minThFAST"];
        
        // 创建ORB提取器
        mpORBextractor = new ORB_SLAM2::ORBextractor(nFeatures, fScaleFactor, nLevels, fIniThFAST, fMinThFAST);
        
        std::cout << "Camera params: fx=" << fx << " fy=" << fy << " cx=" << cx << " cy=" << cy << std::endl;
        std::cout << "ORB params: nFeatures=" << nFeatures << " nLevels=" << nLevels << std::endl;
        std::cout << "ORB Frontend initialized successfully!" << std::endl;
    }
    
    ~ORBFrontendPoseEstimator() {
        if (mpORBextractor) {
            delete mpORBextractor;
            mpORBextractor = nullptr;
        }
        std::cout << "ORB Frontend destroyed" << std::endl;
    }
    
    /**
     * 估计当前帧的位姿
     */
    py::array_t<float> estimate_pose(py::array_t<uint8_t> rgb_image,
                                      py::array_t<float> depth_image,
                                      double timestamp) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        // 转换numpy数组到cv::Mat
        cv::Mat rgb = numpy_to_mat_rgb(rgb_image);
        cv::Mat depth = numpy_to_mat_depth(depth_image);
        
        frame_count_++;
        
        // 转换为灰度图
        cv::Mat gray;
        if(rgb.channels() == 3) {
            cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);
        } else {
            gray = rgb;
        }
        
        // 提取ORB特征
        std::vector<cv::KeyPoint> keypoints;
        cv::Mat descriptors;
        (*mpORBextractor)(gray, cv::Mat(), keypoints, descriptors);
        
        std::cout << "Frame " << frame_count_ << ": Extracted " << keypoints.size() << " ORB features" << std::endl;
        
        // 初始化阶段
        if (frame_count_ <= 2) {
            // 保存第一帧/第二帧的特征
            last_keypoints_ = keypoints;
            last_descriptors_ = descriptors.clone();
            last_gray_ = gray.clone();
            
            if (frame_count_ == 2) {
                is_initialized_ = true;
                std::cout << "ORB Frontend initialized after 2 frames" << std::endl;
            }
            
            return mat_to_numpy(cv::Mat::eye(4, 4, CV_32F));
        }
        
        // 特征匹配
        if (!last_descriptors_.empty() && !descriptors.empty()) {
            std::vector<cv::DMatch> matches;
            cv::BFMatcher matcher(cv::NORM_HAMMING);
            matcher.match(last_descriptors_, descriptors, matches);
            
            // 筛选好的匹配
            double max_dist = 0; double min_dist = 100;
            for(int i = 0; i < matches.size(); i++) {
                double dist = matches[i].distance;
                if(dist < min_dist) min_dist = dist;
                if(dist > max_dist) max_dist = dist;
            }
            
            std::vector<cv::DMatch> good_matches;
            for(int i = 0; i < matches.size(); i++) {
                if(matches[i].distance <= std::max(2*min_dist, 30.0)) {
                    good_matches.push_back(matches[i]);
                }
            }
            
            std::cout << "  Good matches: " << good_matches.size() << "/" << matches.size() << std::endl;
            
            // 使用匹配估计位姿变化（简化版本）
            if (good_matches.size() >= 10) {
                // 这里应该使用PnP或本质矩阵来估计位姿
                // 为简化，我们返回一个基于匹配质量的简单估计
                
                // 实际应用中，这里需要：
                // 1. 从匹配中提取3D-2D对应关系
                // 2. 使用cv::solvePnPRansac估计相机位姿
                // 3. 优化位姿
                
                // 当前返回单位矩阵（表示位姿不变）
                // 在实际使用中，需要实现完整的位姿估计
            }
        }
        
        // 保存当前帧信息用于下一帧
        last_keypoints_ = keypoints;
        last_descriptors_ = descriptors.clone();
        last_gray_ = gray.clone();
        
        // 返回位姿（当前简化版本返回单位矩阵）
        return mat_to_numpy(last_pose_);
    }
    
    /**
     * 估计相对位姿
     */
    py::array_t<float> estimate_relative_pose(py::array_t<uint8_t> rgb_image,
                                               py::array_t<float> depth_image,
                                               double timestamp) {
        // 简化版本：返回单位矩阵
        return mat_to_numpy(cv::Mat::eye(4, 4, CV_32F));
    }
    
    int get_init_state() const {
        return is_initialized_ ? 2 : 0;
    }
    
    void reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        frame_count_ = 0;
        last_pose_ = cv::Mat::eye(4, 4, CV_32F);
        is_initialized_ = false;
        last_keypoints_.clear();
        last_descriptors_.release();
        last_gray_.release();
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
    
    // 成员变量
    ORB_SLAM2::ORBextractor* mpORBextractor;
    cv::Mat K_;
    cv::Mat DistCoef_;
    int frame_count_;
    cv::Mat last_pose_;
    int sensor_type_;
    bool is_initialized_;
    
    // 上一帧信息
    std::vector<cv::KeyPoint> last_keypoints_;
    cv::Mat last_descriptors_;
    cv::Mat last_gray_;
    
    std::mutex mutex_;
};


// Python绑定
PYBIND11_MODULE(orb_frontend, m) {
    m.doc() = "ORB-SLAM2 Frontend Pose Estimator (Minimal Version)";
    
    py::class_<ORBFrontendPoseEstimator>(m, "ORBFrontendPoseEstimator")
        .def(py::init<const std::string&, const std::string&, int>(),
             py::arg("vocab_path"),
             py::arg("settings_path"),
             py::arg("sensor_type") = 2)
        .def("estimate_pose", &ORBFrontendPoseEstimator::estimate_pose,
             py::arg("rgb_image"),
             py::arg("depth_image"),
             py::arg("timestamp"))
        .def("estimate_relative_pose", &ORBFrontendPoseEstimator::estimate_relative_pose,
             py::arg("rgb_image"),
             py::arg("depth_image"),
             py::arg("timestamp"))
        .def("get_init_state", &ORBFrontendPoseEstimator::get_init_state)
        .def("reset", &ORBFrontendPoseEstimator::reset);
}
