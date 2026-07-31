/*
 * This file is derived from ORB-SLAM2.
 *
 * Original copyright:
 * Copyright (C) 2014-2016 Raul Mur-Artal, Jose M. M. Montiel and
 * Juan D. Tardos, University of Zaragoza.
 *
 * Modifications for CHOW-SLAM:
 * - Added RGB-D keyframe point-cloud maintenance for the neural frontend.
 * - Runs without an interactive PCL viewer.
 *
 * Modified by Wenxuan Ji et al., 2026-07-31.
 * Distributed under the GNU General Public License v3.0 or later.
 */

#include "pointcloudmapping.h"
#include <KeyFrame.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/io/pcd_io.h> 
#include "Converter.h"
#include "PointCloude.h"
#include "System.h"

using namespace ORB_SLAM2;

PointCloudMapping::PointCloudMapping(double resolution_,double meank_,double thresh_)
: is_data_ready{false}
{
    this->resolution = resolution_;
    this->meank = meank_;
    this->thresh = thresh_;
    statistical_filter.setMeanK(meank);
    statistical_filter.setStddevMulThresh(thresh);
    voxel.setLeafSize( resolution, resolution, resolution);
    globalMap = boost::make_shared< PointCloud >( );

    mappingThread = std::make_shared<std::thread>(std::bind(&PointCloudMapping::mapping, this));
    is_over.store(false);
}

void PointCloudMapping::shutdown()
{
    bStop.store(true);
    cv.notify_one();
    if (mappingThread && mappingThread->joinable())
        mappingThread->join();
}

void PointCloudMapping::insertKeyFrame(KeyFrame* kf, cv::Mat& color, cv::Mat& depth,int idk,vector<KeyFrame*> vpKFs)
{
}

void PointCloudMapping::insertKeyFrame2(KeyFrame* kf, cv::Mat& color, cv::Mat& depth,int idk, vector<KeyFrame*> vpKFs)
{
    if(!loopbusy)
    {
    PointCloude pointcloude;
    pointcloude.pcID = idk;
    pointcloude.T = ORB_SLAM2::Converter::toSE3Quat( kf->GetPose() );
    pointcloude.pcE = generatePointCloud(kf,color,depth);
    PointCloud::Ptr p (new PointCloud);
    pcl::transformPointCloud( *(pointcloude.pcE), *p, pointcloude.T.inverse().matrix());
    *globalMap += *p;
    // Filter outlier points before voxel fusion.
    PointCloud::Ptr tmp1 ( new PointCloud );
    statistical_filter.setInputCloud(globalMap);
    statistical_filter.filter( *tmp1 );
    // Fuse the filtered cloud into the global voxel map.
    voxel.setInputCloud( tmp1 );
    voxel.filter( *globalMap );
    }
}

void PointCloudMapping::saveKeyFramePointCloud(const string &filename,PointCloud::Ptr p)
{
    if(p->empty())
    {
      return;
    }
    pcl::io::savePCDFileBinary(filename, *p );
}

void PointCloudMapping::mergeAllKeyFrame()
{
  PointCloud::Ptr mergeP(new PointCloud);
  for(int i=1;i<=numKeyFrame;i++)
  {
    
    std::ostringstream ostr2;
    ostr2<<i<<"frame.pcd";
    string filename=ostr2.str();
    try
    {
      PointCloud::Ptr p (new PointCloud);
      pcl::io::loadPCDFile(filename,*p);
      *mergeP += *p;
      PointCloud::Ptr tmp1 ( new PointCloud );
      statistical_filter.setInputCloud(mergeP);
      statistical_filter.filter( *tmp1 );
      voxel.setInputCloud( tmp1 );
      voxel.filter( *mergeP );
    }
    catch(const pcl::IOException& e)
    {
      cerr << "Failed to load keyframe point cloud; aborting merge." << endl;
      break;
    }
    
  }
  try
  {
      pcl::io::savePCDFileBinary("map.pcd", *mergeP );
  }
  catch(const pcl::IOException& e)
  {
    cerr << "Failed to save merged point cloud." << endl;
    return;
  }
  
}

pcl::PointCloud< PointCloudMapping::PointT >::Ptr PointCloudMapping::generatePointCloud(KeyFrame* kf, cv::Mat& color, cv::Mat& depth)//,Eigen::Isometry3d T
{
    PointCloud::Ptr tmp( new PointCloud() );
    // point cloud is null ptr
    for ( int m=0; m<depth.rows; m+=3 )
    {
        for ( int n=0; n<depth.cols; n+=3 )
        {
            float d = depth.ptr<float>(m)[n];
            if (d < 0.01 || d>5)
                continue;
            PointT p;
            p.z = d;
            p.x = ( n - kf->cx) * p.z / kf->fx;
            p.y = ( m - kf->cy) * p.z / kf->fy;
            
            p.b = color.ptr<uchar>(m)[n*3];
            p.g = color.ptr<uchar>(m)[n*3+1];
            p.r = color.ptr<uchar>(m)[n*3+2];
                
            tmp->points.push_back(p);
        }
    }
    
    //Eigen::Isometry3d T = ORB_SLAM2::Converter::toSE3Quat( kf->GetPose() );
    //PointCloud::Ptr cloud(new PointCloud);
    //pcl::transformPointCloud( *tmp, *cloud, T.inverse().matrix());
    //cloud->is_dense = false;
    
    return tmp;


}


void PointCloudMapping::save()
{
    pcl::io::savePCDFile("pcd_save/result.pcd", *globalMap);
}
void PointCloudMapping::updatecloud()
{
    mapping_mutex.lock();
	if(!cloudbusy)
	{
	    loopbusy = true;
	    PointCloud::Ptr tmp1(new PointCloud);
    for (std::size_t i = 0; i < currentvpKFs.size(); ++i)
	    {
		for (std::size_t j = 0; j < pointcloud.size(); ++j)
		{   
		    if(static_cast<unsigned long>(pointcloud[j].pcID) == currentvpKFs[i]->mnFrameId)
		    {   
			  Eigen::Isometry3d T = ORB_SLAM2::Converter::toSE3Quat(currentvpKFs[i]->GetPose() );
			  PointCloud::Ptr cloud(new PointCloud);
			  pcl::transformPointCloud( *pointcloud[j].pcE, *cloud, T.inverse().matrix());
			  *tmp1 +=*cloud;
			  pointcloud2.push_back(pointcloud[j]);
			  break;
		    }
		}
	    }
	    
	    pointcloud.clear();
	    pointcloud.swap(pointcloud2);
	    PointCloud::Ptr tmp2(new PointCloud());
	    voxel.setInputCloud( tmp1 );
    voxel.filter( *tmp2 );
    globalMap->swap( *tmp2 );
    loopbusy = false;
    loopcount++;
	}
    mapping_mutex.unlock();
}

void PointCloudMapping::mapping() {
    while (!bStop.load()) {
        KeyFrame* keyframe = nullptr;
        cv::Mat color;
        cv::Mat depth;
        int frame_id = 0;
        std::vector<KeyFrame*> keyframes;

        {
            std::unique_lock<std::mutex> ready_lock(ready_mutex);
            cv.wait(ready_lock, [this] {
                return bStop.load() || is_data_ready;
            });
            if (bStop.load())
                break;

            keyframe = kf_2;
            color = color_2;
            depth = depth_2;
            frame_id = idk_2;
            keyframes = vpKFs_2;
            is_data_ready = false;
        }

        std::lock_guard<std::mutex> mapping_lock(mapping_mutex);
        is_over.store(false);
        insertKeyFrame2(keyframe, color, depth, frame_id, keyframes);
        is_over.store(true);
    }
}

void PointCloudMapping::update_map(KeyFrame* kf, cv::Mat& color, cv::Mat& depth,int idk, vector<KeyFrame*> vpKFs) {
    if (!bStop.load() && mapping_mutex.try_lock()) {
        kf_2 = kf;
        color_2 = color.clone();
        depth_2 = depth.clone();
        idk_2 = idk;
        vpKFs_2 = vpKFs;
        {
            std::lock_guard<std::mutex> lock(ready_mutex);
            is_data_ready = true;
        }
        mapping_mutex.unlock();
        cv.notify_one();
    }
}

PointCloudMapping::~PointCloudMapping() {
    shutdown();
}
