#!/usr/bin/env python3
"""
从CHOW-SLAM配置文件创建ORB-SLAM2格式的配置文件
"""

import yaml
import sys
import os

def create_orb_config_from_chowslam(chowslam_config_path, output_path):
    """从CHOW-SLAM配置创建ORB-SLAM2配置"""
    
    # 读取CHOW-SLAM配置
    with open(chowslam_config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 处理inherit_from
    if 'inherit_from' in config:
        base_config_path = config['inherit_from']
        if not os.path.isabs(base_config_path):
            # 相对于当前工作目录，而不是配置文件目录
            base_config_path = base_config_path
        
        with open(base_config_path, 'r') as f:
            base_config = yaml.safe_load(f)
        
        # 合并配置
        base_config.update(config)
        config = base_config
    
    # 提取相机参数
    cam = config.get('cam', {})
    fx = cam.get('fx', 600.0)
    fy = cam.get('fy', 600.0)
    cx = cam.get('cx', 320.0)
    cy = cam.get('cy', 240.0)
    W = cam.get('W', 640)
    H = cam.get('H', 480)
    
    # 畸变参数
    distortion = cam.get('distortion', [0.0, 0.0, 0.0, 0.0, 0.0])
    k1, k2, p1, p2, k3 = (distortion + [0.0] * 5)[:5]
    
    # 创建ORB-SLAM2配置
    orb_config = f"""%YAML:1.0

#--------------------------------------------------------------------------------------------
# Camera Parameters
#--------------------------------------------------------------------------------------------

# Camera calibration and distortion parameters (OpenCV)
Camera.fx: {fx}
Camera.fy: {fy}
Camera.cx: {cx}
Camera.cy: {cy}

Camera.k1: {k1}
Camera.k2: {k2}
Camera.p1: {p1}
Camera.p2: {p2}
Camera.k3: {k3}

Camera.width: {W}
Camera.height: {H}

# Camera frames per second 
Camera.fps: 30.0

# IR projector baseline times fx (aprox.)
Camera.bf: 40.0

# Color order of the images (0: BGR, 1: RGB. It is ignored if images are grayscale)
Camera.RGB: 1

# Close/Far threshold. Baseline times.
ThDepth: 40.0

# Depthmap values factor 
DepthMapFactor: 5000.0

#--------------------------------------------------------------------------------------------
# ORB Parameters
#--------------------------------------------------------------------------------------------

# ORB Extractor: Number of features per image
ORBextractor.nFeatures: 1000

# ORB Extractor: Scale factor between levels in the scale pyramid 	
ORBextractor.scaleFactor: 1.2

# ORB Extractor: Number of levels in the scale pyramid	
ORBextractor.nLevels: 8

# ORB Extractor: Fast threshold
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7

#--------------------------------------------------------------------------------------------
# Viewer Parameters
#--------------------------------------------------------------------------------------------
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3
Viewer.ViewpointX: 0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500
"""
    
    # 保存配置
    with open(output_path, 'w') as f:
        f.write(orb_config)
    
    print(f"✅ ORB-SLAM2配置已创建: {output_path}")
    print(f"   相机参数: fx={fx}, fy={fy}, cx={cx}, cy={cy}")
    print(f"   图像尺寸: {W}x{H}")
    print(f"   畸变参数: k1={k1}, k2={k2}, p1={p1}, p2={p2}, k3={k3}")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("用法: python create_orb_config.py <chowslam_config.yaml> [output.yaml]")
        print("示例: python create_orb_config.py configs/Tum/fr1_desk.yaml configs/TUM_RGBD_fr1_desk.yaml")
        sys.exit(1)
    
    chowslam_config = sys.argv[1]
    output_config = sys.argv[2] if len(sys.argv) > 2 else 'configs/TUM_RGBD_auto.yaml'
    
    if not os.path.exists(chowslam_config):
        print(f"❌ 配置文件不存在: {chowslam_config}")
        sys.exit(1)
    
    create_orb_config_from_chowslam(chowslam_config, output_config)
