# ORB-SLAM2 前端位姿估计Python封装

本模块将ORB-SLAM2的前端位姿估计功能封装为Python模块，供CHOW-SLAM的tracker使用。

## 功能特性

- ✅ **双模式支持**: 
  - `absolute`: 直接估计绝对位姿
  - `relative`: 估计帧间相对位姿后累积

- ✅ **自动初始化**: ORB-SLAM2前端需要2帧初始化，初始化前自动使用备用运动模型

- ✅ **故障恢复**: 位姿估计失败时自动回退到constant_speed模型

- ✅ **最小改动**: 所有功能封装在独立模块中，对原代码改动最小

## 目录结构

```
orb_slam_wrapper/
├── orb_frontend_wrapper.cpp    # C++ Python绑定代码
├── CMakeLists.txt              # 编译配置
├── build.sh                    # 编译脚本
└── README.md                   # 本文档

mp_slam/
└── orb_pose_estimator.py       # Python封装模块
```

## 安装步骤

### 1. 安装依赖

```bash
# 安装pybind11
pip install pybind11

# 确保已安装OpenCV (C++版本)
# 一般已经通过ORB-SLAM2安装
```

### 2. 编译C++模块

```bash
cd orb_slam_wrapper
bash build.sh
```

编译成功后会在当前目录生成 `orb_frontend.*.so` 文件。

### 3. 验证安装

```bash
# 测试Python模块
python -c "from mp_slam.orb_pose_estimator import ORBPoseEstimator; print('OK')"

# 运行完整测试
cd mp_slam
python orb_pose_estimator.py
```

## 使用方法

### 在配置文件中启用

编辑您的配置文件（例如 `configs/Replica/room0.yaml`），添加以下参数：

```yaml
tracking:
  use_orb_pose: true        # 启用ORB位姿估计
  orb_mode: 'relative'      # 'absolute' 或 'relative'
```

### 直接在代码中使用

```python
from mp_slam.orb_pose_estimator import ORBPoseEstimator
import torch

# 创建估计器
estimator = ORBPoseEstimator(
    vocab_path='ORB_SLAM2/Vocabulary/ORBvoc.txt',  # 可选
    settings_path='ORB_SLAM2/Examples/RGB-D/TUM1.yaml',  # 可选
    mode='relative',  # 'absolute' 或 'relative'
    device='cuda'
)

# 估计位姿
rgb = torch.rand(480, 640, 3)  # RGB图像 [H, W, 3]
depth = torch.rand(480, 640)   # 深度图像 [H, W]
timestamp = 0.033

pose = estimator.estimate(rgb, depth, timestamp)  # 返回 4x4 位姿矩阵

# 检查状态
print(estimator.get_state_info())
```

## 工作原理

### 位姿估计流程

```
输入: RGB图像 + 深度图像
  ↓
检查初始化状态
  ↓
未初始化 (帧数<2) ──→ 返回单位矩阵或使用CV模型
  ↓
已初始化
  ↓
特征提取 (ORB)
  ↓
特征匹配
  ↓
PnP位姿求解 / 运动模型
  ↓
位姿优化
  ↓
输出: 4x4位姿矩阵
```

### 两种工作模式

**1. Absolute模式**
- 直接估计当前帧在世界坐标系中的绝对位姿
- 适合有良好初始化的场景
- 误差不会累积，但对特征匹配要求高

**2. Relative模式**（推荐）
- 估计当前帧相对于上一帧的位姿变换
- 然后与上一帧位姿相乘得到当前位姿
- 更鲁棒，适合连续跟踪

### 初始化机制

```python
Frame 1: 未初始化 → 使用CV模型
Frame 2: 未初始化 → 使用CV模型
Frame 3: 已初始化 → 开始使用ORB估计
Frame 4+: 已初始化 → 使用ORB估计
```

## API参考

### ORBPoseEstimator

#### 初始化参数

- `vocab_path` (str, optional): ORB词典文件路径
- `settings_path` (str, optional): 相机配置文件路径
- `mode` (str): 'absolute' 或 'relative'
- `sensor_type` (int): 传感器类型 (0:单目, 1:双目, 2:RGBD)
- `device` (str): PyTorch设备 ('cuda' 或 'cpu')

#### 方法

**estimate(rgb, depth, timestamp)**
- 估计相机位姿
- 返回: 4x4 位姿矩阵 (torch.Tensor)

**is_ready()**
- 检查估计器是否已初始化
- 返回: bool

**reset()**
- 重置估计器状态

**get_state_info()**
- 获取当前状态信息
- 返回: dict

## 故障排除

### 编译失败

**问题**: `pybind11 not found`
```bash
# 解决方案
pip install pybind11
# 或指定路径
export pybind11_DIR=/path/to/pybind11
```

**问题**: `OpenCV not found`
```bash
# 解决方案：确保OpenCV已正确安装
pkg-config --modversion opencv
```

### 运行时错误

**问题**: `ImportError: orb_frontend not found`
```bash
# 确认.so文件已生成
ls orb_slam_wrapper/*.so

# 确认Python能找到模块
python -c "import sys; sys.path.insert(0, 'orb_slam_wrapper'); import orb_frontend"
```

**问题**: ORB估计总是失败
```bash
# 检查状态信息
from mp_slam.orb_pose_estimator import ORBPoseEstimator
est = ORBPoseEstimator()
print(est.get_state_info())
```

## 性能优化建议

1. **使用GPU**: 设置 `device='cuda'` 加速特征提取
2. **调整特征数**: 在settings文件中调整 `ORBextractor.nFeatures`
3. **适当降采样**: 对高分辨率图像可以先降采样

## 与原ORB-SLAM2的区别

| 功能 | 原ORB-SLAM2 | 本模块 |
|------|------------|--------|
| 闭环检测 | ✅ | ❌ 不使用 |
| 局部建图 | ✅ | ❌ 不使用 |
| 前端跟踪 | ✅ | ✅ 使用 |
| 位姿估计 | ✅ | ✅ 使用 |
| 地图管理 | ✅ | ❌ 由CHOW-SLAM管理 |

我们只提取了ORB-SLAM2的**前端位姿估计**模块，与CHOW-SLAM的建图系统配合使用。

## 配置示例

完整配置示例见 `configs/orb_tracking_example.yaml`

## 许可证

本模块基于ORB-SLAM2，遵循GPLv3许可证。

## 参考资料

- [ORB-SLAM2 论文](https://arxiv.org/abs/1610.06475)
- [ORB-SLAM2 GitHub](https://github.com/raulmur/ORB_SLAM2)
- [CHOW-SLAM 论文](https://arxiv.org/abs/2310.07896)
