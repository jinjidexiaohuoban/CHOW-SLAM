/*
 * This file is part of CHOW-SLAM.
 *
 * It supports the CHOW-SLAM integration with ORB-SLAM2.
 * Copyright (C) 2026 Wenxuan Ji et al.
 * Created: 2026-07-31.
 *
 * CHOW-SLAM is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free
 * Software Foundation, either version 3 of the License, or any later version.
 */

#ifndef POINTCLOUDE_H
#define POINTCLOUDE_H

#include "thirdparty/flann_unordered_map_serialize_fix.h"

#include <Eigen/Geometry>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace ORB_SLAM2
{

class PointCloude
{
public:
    typedef pcl::PointXYZRGBA PointT;
    typedef pcl::PointCloud<PointT> PointCloud;

    PointCloud::Ptr pcE;
    Eigen::Isometry3d T;
    int pcID = -1;
};

class PointCloude2
{
public:
    typedef pcl::PointCloud<pcl::PointXYZRGBA> PointCloud;

    PointCloud::Ptr pcE;
    int pcID = -1;
};

} // namespace ORB_SLAM2

#endif // POINTCLOUDE_H
