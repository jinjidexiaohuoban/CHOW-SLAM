"""ORB-SLAM2 frontend pose estimator used by CHOW-SLAM."""

import numpy as np
import torch
from typing import Optional
import sys
import os

# 添加ORB wrapper路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'orb_slam_wrapper'))

try:
    import orb_frontend
    CPP_AVAILABLE = True
    CPP_IMPORT_ERROR = None
except ImportError as exc:
    orb_frontend = None
    CPP_AVAILABLE = False
    CPP_IMPORT_ERROR = exc

class ORBPoseEstimator:
    """
    ORB pose estimator that restores metric depth values before frontend use.
    """
    
    def __init__(self, 
                 vocab_path: Optional[str] = None,
                 settings_path: Optional[str] = None,
                 mode: str = 'relative',
                 sensor_type: int = 2,
                 device: str = 'cuda',
                 png_depth_scale: float = 5000.0):
        """
        Args:
            png_depth_scale: Dataset depth scale restored for ORB-SLAM2.
        """
        self.vocab_path = vocab_path
        self.settings_path = settings_path
        self.mode = mode
        self.sensor_type = sensor_type
        self.device = device
        self.png_depth_scale = png_depth_scale  # 关键参数！
        
        self.cpp_estimator = None
        self.is_initialized = False
        self.frame_id = 0
        self.last_pose = None
        self.last_pose_np = None
        self.last_absolute_pose_np = None
        self.last_relative_delta_np = None
        self.last_tracking_ok = False
        self.last_tracking_state = None
        
        # 延迟初始化（避免多进程pickle问题）
        self._init_cpp_estimator()
    
    def _init_cpp_estimator(self):
        """初始化C++估计器"""
        if not CPP_AVAILABLE:
            print(
                "Warning: ORB frontend is unavailable; build it with "
                "`cd orb_slam_wrapper && ./build_full.sh`. "
                f"Import error: {CPP_IMPORT_ERROR}"
            )
            return
        
        try:
            self.cpp_estimator = orb_frontend.ORBFrontendPoseEstimator(
                self.vocab_path, 
                self.settings_path, 
                self.sensor_type
            )
            print("✅ ORB Frontend initialized successfully!")
        except Exception as e:
            print(f"Error initializing ORB frontend: {e}")
            self.cpp_estimator = None
    
    def is_ready(self) -> bool:
        """检查是否准备好进行位姿估计"""
        if self.cpp_estimator is None:
            return False
        
        # 使用C++端的初始化状态
        try:
            init_state = self.cpp_estimator.get_init_state()
            # 0: NOT_INITIALIZED, 1: INITIALIZING, 2: INITIALIZED
            return init_state >= 2  # 完全初始化后才ready
        except:
            return False
    
    def set_initial_pose(self, pose: np.ndarray):
        """设置初始位姿"""
        if self.cpp_estimator is not None:
            self.cpp_estimator.set_initial_pose(pose)
        try:
            pose_np = np.asarray(pose, dtype=np.float32)
            if pose_np.shape == (4, 4):
                # set_initial_pose() receives ORB-SLAM2 Tcw; cache Twc so
                # relative mVelocity integration starts from the same frame.
                self.last_pose_np = np.linalg.inv(pose_np).astype(np.float32)
                self.last_pose = None
        except Exception:
            self.last_pose_np = None

    def get_init_state(self) -> int:
        """获取初始化状态"""
        if self.cpp_estimator is not None:
            return self.cpp_estimator.get_init_state()
        return 0

    def _refresh_tracking_status(self) -> bool:
        """Read the latest ORB-SLAM2 tracking status exposed by the wrapper."""
        self.last_tracking_state = None
        self.last_tracking_ok = True
        if self.cpp_estimator is None:
            self.last_tracking_ok = False
            return False
        try:
            if hasattr(self.cpp_estimator, "get_tracking_state"):
                self.last_tracking_state = int(self.cpp_estimator.get_tracking_state())
        except Exception:
            self.last_tracking_state = None
        try:
            if hasattr(self.cpp_estimator, "last_tracking_ok"):
                self.last_tracking_ok = bool(self.cpp_estimator.last_tracking_ok())
            elif self.last_tracking_state is not None:
                self.last_tracking_ok = self.last_tracking_state != 3
        except Exception:
            self.last_tracking_ok = self.last_tracking_state != 3
        return self.last_tracking_ok


    def estimate(self, 
                 rgb: torch.Tensor, 
                 depth: torch.Tensor, 
                 timestamp: float) -> torch.Tensor:
        """
        估计相机位姿
        
        Args:
            rgb: RGB图像 [H, W, 3], torch.Tensor (0-1范围)
            depth: 深度图像 [H, W], torch.Tensor (CHOW-SLAM处理后的米为单位)
            timestamp: 时间戳
            
        Returns:
            pose: 4x4位姿矩阵 (torch.Tensor)
        """
     
        
        if self.cpp_estimator is None:
            self._init_cpp_estimator()
        
        if self.cpp_estimator is None:
            # 降级到单位矩阵
            return torch.eye(4, dtype=torch.float32, device=self.device)
        
        # 转换输入为numpy
        if isinstance(rgb, torch.Tensor):
            rgb_np = (rgb.cpu().numpy() ).astype(np.uint8)
        else:
            rgb_np = rgb.astype(np.uint8)
        
        if isinstance(depth, torch.Tensor):
            depth_np = depth.cpu().numpy().astype(np.float32)
        else:
            depth_np = depth.astype(np.float32)
        
        # 智能检测深度值类型
        # 如果深度值范围在0-20之间，说明是CHOW-SLAM处理过的米为单位，需要乘以scale
        # 如果深度值范围在1000-65535之间，说明是原始PNG值，直接使用
        max_depth = depth_np.max()
        
        if max_depth < 50:  # 米为单位 (CHOW-SLAM处理过的)
            depth_np_for_orb = depth_np * self.png_depth_scale
            data_source = "CHOW-SLAM processed"
        else:  # 原始PNG值
            depth_np_for_orb = depth_np
            data_source = "Raw PNG"
        
        if self.frame_id <= 1:
            print(f"Frame {self.frame_id}: {data_source} data")
            print(f"  Input depth range: [{depth_np.min():.3f}, {depth_np.max():.3f}]")
            print(f"  ORB depth range: [{depth_np_for_orb.min():.1f}, {depth_np_for_orb.max():.1f}]")
        
        # 确保RGB是HWC格式
        if rgb_np.ndim == 3 and rgb_np.shape[0] == 3:
            rgb_np = np.transpose(rgb_np, (1, 2, 0))
        
        mode = str(self.mode).lower()
        if mode == 'absolute':
            # 直接估计绝对位姿 (Twc: camera to world)
            pose_np = self.cpp_estimator.estimate_pose(rgb_np, depth_np_for_orb, timestamp)
            pose_np = np.asarray(pose_np, dtype=np.float32)
            self.last_relative_delta_np = None
        else:  # relative
            # C++ returns inverse(mVelocity), i.e. the c2w delta from last
            # camera to current camera. Compose on the right:
            #   Twc_current = Twc_last @ T_last_current.
            delta_np = self.cpp_estimator.estimate_relative_pose(rgb_np, depth_np_for_orb, timestamp)
            delta_np = np.asarray(delta_np, dtype=np.float32)
            if self.last_pose_np is None:
                self.last_pose_np = np.eye(4, dtype=np.float32)
            if delta_np.shape != (4, 4) or not np.isfinite(delta_np).all():
                pose_np = np.full((4, 4), np.nan, dtype=np.float32)
                self.last_relative_delta_np = None
            else:
                pose_np = (self.last_pose_np @ delta_np).astype(np.float32)
                self.last_relative_delta_np = delta_np.copy()

        tracking_ok = self._refresh_tracking_status()
        self.last_absolute_pose_np = None
        if tracking_ok and hasattr(self.cpp_estimator, "get_last_pose"):
            absolute_pose_np = np.asarray(
                self.cpp_estimator.get_last_pose(),
                dtype=np.float32,
            )
            if (
                absolute_pose_np.shape == (4, 4)
                and np.isfinite(absolute_pose_np).all()
            ):
                self.last_absolute_pose_np = absolute_pose_np.copy()
        pose_valid = (
            pose_np.shape == (4, 4)
            and np.isfinite(pose_np).all()
        )
        if not tracking_ok or not pose_valid:
            state_msg = "unknown" if self.last_tracking_state is None else str(self.last_tracking_state)
            print(
                f"[ORB] invalid pose at frame {self.frame_id}: "
                f"tracking_ok={tracking_ok}, state={state_msg}, mode={mode}"
            )
            self.last_relative_delta_np = None
            self.is_initialized = False
            self.frame_id += 1
            return torch.empty((0, 0), dtype=torch.float32, device=self.device)
        
        # 转换为torch tensor
        pose = torch.from_numpy(pose_np).float().to(self.device)
        
        # 保存位姿
        self.last_pose_np = pose_np.copy()
        self.last_pose = pose.clone()
        self.is_initialized = True
        self.frame_id += 1
        return pose

    def reset(self):
        """重置估计器状态"""
        self.is_initialized = False
        self.frame_id = 0
        self.last_pose = None
        self.last_pose_np = None
        self.last_absolute_pose_np = None
        self.last_relative_delta_np = None
        self.last_tracking_ok = False
        self.last_tracking_state = None
        
        # 重新初始化C++估计器
        if self.cpp_estimator is not None:
            try:
                # ORB-SLAM2的reset
                # self.cpp_estimator.reset()  # 如果有这个方法的话
                pass
            except:
                pass
