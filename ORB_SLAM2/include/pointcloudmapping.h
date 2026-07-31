/*
 * This file is derived from ORB-SLAM2.
 *
 * Original copyright:
 * Copyright (C) 2014-2016 Raul Mur-Artal, Jose M. M. Montiel and
 * Juan D. Tardos, University of Zaragoza.
 *
 * Modifications for CHOW-SLAM:
 * - Declares headless RGB-D keyframe point-cloud maintenance.
 *
 * Modified by Wenxuan Ji et al., 2026-07-31.
 * Distributed under the GNU General Public License v3.0 or later.
 */

#ifndef POINTCLOUDMAPPING_H
#define POINTCLOUDMAPPING_H

#include "System.h"
#include "PointCloude.h"
#include <atomic>
#include <memory>
#include <mutex>
#include <vector>
#include <pcl/common/transforms.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/statistical_outlier_removal.h>

#include <thread>
#include <condition_variable>

using namespace ORB_SLAM2;

    class PointCloudMapping {
    public:
        typedef pcl::PointXYZRGBA PointT;
        typedef pcl::PointCloud<PointT> PointCloud;

        PointCloudMapping(double resolution_, double meank_, double thresh_);

        ~PointCloudMapping();

        void save();

        void insertKeyFrame(KeyFrame *kf, cv::Mat &color, cv::Mat &depth, int idk, vector<KeyFrame *> vpKFs);

        void insertKeyFrame2(KeyFrame *kf, cv::Mat &color, cv::Mat &depth, int idk, vector<KeyFrame *> vpKFs);

        void shutdown();

        void inserttu(cv::Mat &color, cv::Mat &depth, int idk);

        int loopcount = 0;
        vector<KeyFrame *> currentvpKFs;
        bool cloudbusy = false;
        bool loopbusy = false;

        void updatecloud();


        void update_map(KeyFrame* kf, cv::Mat& color, cv::Mat& depth,int idk, vector<KeyFrame*> vpKFs);
        void mapping();

        std::atomic_bool bStop{false};
        int numKeyFrame = 0;

        void saveKeyFramePointCloud(const string &filename, PointCloud::Ptr p);

        void mergeAllKeyFrame();

        PointCloud::Ptr globalMap;

    protected:
        PointCloud::Ptr generatePointCloud(KeyFrame *kf, cv::Mat &color, cv::Mat &depth);



        vector<PointCloude> pointcloud;
        vector<PointCloude> pointcloud2;
        vector<PointCloude2> pointcloud3;
        // data to generate point clouds
        vector<KeyFrame *> keyframes;
        vector<cv::Mat> colorImgs;
        vector<cv::Mat> depthImgs;
        vector<cv::Mat> colorImgks;
        vector<cv::Mat> depthImgks;
        vector<int> ids;
        mutex keyframeMutex;
        uint16_t lastKeyframeSize = 0;

        double resolution = 0.01;
        double meank = 50;
        double thresh = 1;
        pcl::VoxelGrid<PointT> voxel;
        pcl::StatisticalOutlierRemoval<PointT> statistical_filter;

        std::shared_ptr<std::thread> mappingThread;
        std::condition_variable cv;
        std::mutex mapping_mutex;
        std::mutex ready_mutex;
        bool is_data_ready = false;
        std::atomic_bool is_over{false};
        KeyFrame *kf_2;
        cv::Mat color_2;
        cv::Mat depth_2;
        int idk_2;
        std::vector<KeyFrame*> vpKFs_2;
    };

#endif // POINTCLOUDMAPPING_H
