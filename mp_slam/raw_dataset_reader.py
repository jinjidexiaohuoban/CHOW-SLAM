"""
原始数据集读取器 - 直接从TUM数据集读取，不经过CHOW-SLAM处理
"""

import os
import cv2
import numpy as np
from typing import Optional, Dict, Any

class RawTUMDatasetReader:
    """直接从TUM数据集读取原始数据"""
    
    def __init__(self, dataset_path: str, association_file: str):
        """
        Args:
            dataset_path: TUM数据集路径，如 /path/to/rgbd_dataset_freiburg1_desk
            association_file: 关联文件路径，如 ORB_SLAM2/Examples/RGB-D/associations/fr1_desk.txt
        """
        self.dataset_path = dataset_path
        self.association_file = association_file
        self.associations = []
        self.current_index = 0
        
        self._load_associations()
    
    def _load_associations(self):
        """加载关联文件"""
        if not os.path.exists(self.association_file):
            raise FileNotFoundError(f"Association file not found: {self.association_file}")
        
        with open(self.association_file, 'r') as f:
            for line in f:
                if line.startswith('#'):
                    continue
                parts = line.strip().split()
                if len(parts) >= 4:
                    # timestamp_rgb rgb_file timestamp_depth depth_file
                    self.associations.append({
                        'timestamp': float(parts[0]),
                        'rgb_file': parts[1],
                        'depth_file': parts[3]
                    })
        
        print(f"✅ Loaded {len(self.associations)} image pairs from {self.association_file}")
    
    def get_frame(self, frame_id: int) -> Optional[Dict[str, Any]]:
        """
        获取指定帧的原始数据
        
        Args:
            frame_id: 帧ID (0-based)
            
        Returns:
            dict with keys: 'rgb', 'depth', 'timestamp' or None if not available
        """
        if frame_id >= len(self.associations):
            return None
        
        assoc = self.associations[frame_id]
        
        # 构建完整路径
        rgb_path = os.path.join(self.dataset_path, assoc['rgb_file'])
        depth_path = os.path.join(self.dataset_path, assoc['depth_file'])
        
        # 检查文件是否存在
        if not os.path.exists(rgb_path) or not os.path.exists(depth_path):
            print(f"Warning: Frame {frame_id} files not found")
            return None
        
        try:
            # 读取RGB图像
            rgb_img = cv2.imread(rgb_path)
            if rgb_img is None:
                print(f"Warning: Failed to load RGB image: {rgb_path}")
                return None
            
            # 转换BGR到RGB
            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
            
            # 读取深度图像 (16位PNG，原始值)
            depth_img = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
            if depth_img is None:
                print(f"Warning: Failed to load depth image: {depth_path}")
                return None
            
            # 转换数据类型
            rgb_np = rgb_img.astype(np.uint8)
            depth_np = depth_img.astype(np.float32)  # 保持原始深度值！
            
            return {
                'rgb': rgb_np,
                'depth': depth_np,
                'timestamp': assoc['timestamp']
            }
            
        except Exception as e:
            print(f"Error loading frame {frame_id}: {e}")
            return None
    
    def get_total_frames(self) -> int:
        """获取总帧数"""
        return len(self.associations)
