import time
import os
import copy
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import cv2
from utils import colormap_image
import numpy as np


from model.utils import pose_dist_matrix

from datasets.dataset import get_dataset
from tools.frame_visualizer import render_model_frame, save_frame_panel

import queue as pyqueue

# 导入ORB位姿估计器
try:
    from mp_slam.orb_pose_estimator import ORBPoseEstimator
    from mp_slam.raw_dataset_reader import RawTUMDatasetReader
    ORB_AVAILABLE = True
except ImportError:
    print("Warning: ORB Pose Estimator not available")
    ORB_AVAILABLE = False



class Tracker():
    def __init__(self, config, slam_ctx, kf_queue=None, ba_queue=None, stop_event=None) -> None:
        """
        Args:
            config:   plain config dict.
            slam_ctx: _SlamCtx shared with the mapping subprocess.
        """
        self.config = config
        self.slam = slam_ctx
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # dataset constructed here, inside the subprocess
        self.dataset = get_dataset(config)

        self.tracking_idx = slam_ctx.tracking_idx
        self.mapping_idx = slam_ctx.mapping_idx
        self.share_model = slam_ctx.model
        self.share_model.set_dataset(self.dataset)
        self.est_c2w_data = slam_ctx.est_c2w_data
        self.tracking_best_loss_data = getattr(slam_ctx, 'tracking_best_loss_data', None)
        self.est_c2w_data_orb = torch.zeros((self.dataset.num_frames, 4, 4)).to(self.device)

        self.est_c2w_data_rel = slam_ctx.est_c2w_data_rel
        self.pose_gt = slam_ctx.pose_gt
        # The tracker already runs in a spawned subprocess. Keep the loader
        # single-process to avoid nested worker overhead and serialization.
        self.data_loader = DataLoader(self.dataset, num_workers=0)
        self.prev_mapping_idx = -1
        self.global_step = 0

        self.keyframe = slam_ctx.keyframeDatabase
        # output_dim=3时不使用rsdf
        mapping_cfg = self.config.get('mapping', {})
        self.tracking_loss_keyframe_thresh = float(
            mapping_cfg.get('tracking_loss_keyframe_thresh', 2.2)
        )
        self.tracking_loss_keyframe_min_gap = max(0, int(mapping_cfg.get(
            'tracking_loss_keyframe_min_gap',
            10
        )))
        self.last_tracking_loss_kf_id = -1
        output_dir = os.path.join(self.config['data']['output'], self.config['data']['exp_name'])
        self.output_dir = output_dir
        self.visualization_cfg = self.config.get('visualization', {})
        self.visualization_enabled = bool(self.visualization_cfg.get('enable', False))
        self.visualization_output = (
            self.visualization_cfg.get('output') or os.path.join(output_dir, 'vis')
        )
        self.save_tracking_vis = bool(self.visualization_cfg.get('save_tracking_vis', False))
        self.tracking_vis_freq = max(1, int(self.visualization_cfg.get('tracking_vis_freq', 50)))
        self.tracking_vis_inside_freq = max(
            1, int(self.visualization_cfg.get('tracking_vis_inside_freq', 25))
        )

        self.tracking_loss_ba_thresh = float(mapping_cfg.get(
            'tracking_loss_ba_thresh',
            self.tracking_loss_keyframe_thresh + 0.1,
        ))
        print(
            f"[TrackingLoss] keyframe_thresh={self.tracking_loss_keyframe_thresh:.6f}, "
            f"ba_thresh={self.tracking_loss_ba_thresh:.6f}"
        )
        self.tracking_loss_ba_window = max(1, int(mapping_cfg.get(
            'tracking_loss_ba_window',
            10,
        )))
        self.tracking_loss_ba_extra_delta = float(mapping_cfg.get(
            'tracking_loss_ba_extra_delta',
            0.006
        ))
        self.tracking_loss_ba_extra_max = 1
        self.last_tracking_loss_ba_id = -1
        self.tracking_loss_ba_window_start_id = -1
        self.tracking_loss_ba_window_base_loss = None
        self.tracking_loss_ba_extra_count = 0
        self.ba_queue = ba_queue if ba_queue is not None else getattr(slam_ctx, 'ba_queue', None)
        self.kf_queue = kf_queue if kf_queue is not None else slam_ctx.kf_queue

        self.stop_event = stop_event if stop_event is not None else slam_ctx.stop_event
        
        # ORB 位姿估计器：Tracker 在子进程内构造，此处可直接初始化（无需延迟 / pickle 规避）
        self.orb_estimator = None
        self.orb_config = None
        self.raw_dataset_reader = None  # 原始数据集读取器
        tracking_cfg = self.config.get('tracking', {})
        self.orb_pose_mode = str(tracking_cfg.get('orb_mode', 'absolute')).lower()
        self.orb_reject_large_delta = bool(tracking_cfg.get('orb_reject_large_delta', False))
        self.orb_delta_trans_thresh = float(tracking_cfg.get('orb_delta_trans_thresh', 0.25))
        self.orb_delta_rot_thresh_deg = float(tracking_cfg.get('orb_delta_rot_thresh_deg', 25.0))
        self.orb_update_last_on_reject = bool(tracking_cfg.get('orb_update_last_on_reject', False))
        self.last_orb_c2w_abs = None
        
        if ORB_AVAILABLE and self.config['tracking']['use_orb_pose']:
            print("settings_path:", self.config['tracking']['orb_settings_path'])
            self.orb_config = {
                'mode': self.config['tracking']['orb_mode'],
                'vocab_path': self.config['tracking']['orb_vocab_path'],
                'settings_path': self.config['tracking']['orb_settings_path'],
                'device': self.device,
                'png_depth_scale': self.config['cam']['png_depth_scale']  # 关键！传递深度缩放因子
            }
            
            if self.config['dataset'] == 'tum':
                # 初始化原始数据集读取器
                try:
                    self.dataset_path = self.config['data']['datadir']
                    association_file = self.config['tracking']['association_file']
                    self.raw_dataset_reader = RawTUMDatasetReader(self.dataset_path, association_file)
                    print(f"✅ Raw dataset reader initialized: {self.dataset_path}")
                except Exception as e:
                    print(f"Warning: Failed to initialize raw dataset reader: {e}")
                    self.raw_dataset_reader = None
                
                self.load_gt_poses()

            try:
                self.orb_estimator = ORBPoseEstimator(
                    vocab_path=self.orb_config['vocab_path'],
                    settings_path=self.orb_config['settings_path'],
                    mode=self.orb_config['mode'],
                    device=self.orb_config['device'],
                    png_depth_scale=self.orb_config['png_depth_scale'],
                )
                print(
                    f"✅ ORB Pose Estimator initialized in __init__ with mode: "
                    f"{self.orb_config['mode']}, depth_scale: "
                    f"{self.orb_config.get('png_depth_scale', 5000.0)}"
                )
            except Exception as e:
                print(f"Warning: Failed to initialize ORB estimator in __init__: {e}")
                self.orb_estimator = None
                self.orb_config = None

    def load_gt_poses(self):
        """加载GT位姿"""
        try:
            gt_file = os.path.join(self.dataset_path, 'groundtruth.txt')
            if os.path.exists(gt_file):
                self.gt_poses = {}
                with open(gt_file, 'r') as f:
                    for line in f:
                        if line.startswith('#'):
                            continue
                        parts = line.strip().split()
                        if len(parts) >= 8:
                            timestamp = float(parts[0])
                            # 位置
                            tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
                            # 四元数 (x,y,z,w)
                            qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
                            
                            # 转换为4x4矩阵
                            pose_matrix = self.quaternion_to_matrix(qx, qy, qz, qw, tx, ty, tz)
                            self.gt_poses[timestamp] = pose_matrix
                # pose_matrix_0 = self.gt_poses[min(self.gt_poses.keys())]
                # print("pose_matrix_0:",pose_matrix_0)
                print(f"✅ 加载了{len(self.gt_poses)}个GT位姿")
            else:
                print("⚠️  未找到groundtruth.txt文件")
                self.gt_poses = {}
        except Exception as e:
            print(f"⚠️  GT位姿加载失败: {e}")
            self.gt_poses = {}

    def pose_matrix_from_quaternion(self, pvec):
        """ convert 4x4 pose matrix to (t, q) """
        from scipy.spatial.transform import Rotation

        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(pvec[3:]).as_matrix()
        pose[:3, 3] = pvec[:3]
        return pose

    def quaternion_to_matrix(self, qx, qy, qz, qw, tx, ty, tz):
        """四元数转换为4x4变换矩阵"""
        # 归一化四元数
        norm = np.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
        qx, qy, qz, qw = qx/norm, qy/norm, qz/norm, qw/norm
        
        # 转换为旋转矩阵
        R = np.array([
            [1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw)],
            [2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
            [2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)]
        ])
        
        # 构建4x4矩阵
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [tx, ty, tz]
        return T

    def find_closest_gt_pose(self, timestamp):
        """找到最接近的GT位姿"""
        if not self.gt_poses:
            return None
        
        closest_time = min(self.gt_poses.keys(), key=lambda t: abs(t - timestamp))
        if abs(closest_time - timestamp) < 0.1:  # 100ms内
    
            return self.gt_poses[closest_time]
        elif abs(closest_time - timestamp) < 0.2:
            return self.gt_poses[closest_time]
        else:
            return None    


    def _safe_pose_inverse(self, pose: torch.Tensor) -> torch.Tensor:
        try:
            return torch.linalg.inv(pose)
        except RuntimeError:
            return torch.linalg.pinv(pose)

    def orb_tracking_render(self, batch, frame_id):
        """Use ORB geometric tracking to initialize neural pose refinement."""
        if self.orb_estimator is None:
            print(f"Frame {frame_id}: ORB estimator not available")
            return

        if self.config['dataset'] != 'tum':
            self.raw_dataset_reader = True

        effective_orb_pose_mode = self.orb_pose_mode
        if effective_orb_pose_mode in ('abs', 'direct'):
            effective_orb_pose_mode = 'absolute'
        elif effective_orb_pose_mode in ('rel', 'delta', 'relative_init'):
            effective_orb_pose_mode = 'relative'
        elif effective_orb_pose_mode not in ('absolute', 'relative'):
            effective_orb_pose_mode = 'absolute'

        if hasattr(self.orb_estimator, 'mode'):
            if self.orb_estimator.mode != effective_orb_pose_mode:
                print(
                    f"[ORB] switch frontend mode at frame {frame_id}: "
                    f"{self.orb_estimator.mode} -> {effective_orb_pose_mode}"
                )
            self.orb_estimator.mode = effective_orb_pose_mode

        initial_pose = None
        if self.raw_dataset_reader is not None:
            if self.config['dataset'] == 'tum':
                raw_data = self.raw_dataset_reader.get_frame(frame_id)
                timestamp = self.dataset.timestamp[frame_id]
                initial_pose = self.find_closest_gt_pose(timestamp)
            else:
                raw_data = True
                timestamp = self.dataset.timestamp[frame_id]
                initial_pose = self.dataset.poses_raw[frame_id]

            if raw_data is not None:
                if frame_id == 0 and initial_pose is not None:
                    initial_tcw = np.linalg.inv(initial_pose).astype(np.float32)
                    self.orb_estimator.set_initial_pose(initial_tcw)

                if self.orb_estimator.get_init_state() >= 2:
                    print(f"Frame {frame_id}: ORB-SLAM2 initialized")

                if self.config['dataset'] == 'tum':
                    rgb_path = self.dataset.color_paths[frame_id]
                else:
                    rgb_path = self.dataset.img_files[frame_id]
                depth_path = self.dataset.depth_paths[frame_id]
                depth_np = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
                rgb_np = cv2.imread(rgb_path)
                if rgb_np is None:
                    raise FileNotFoundError(f"Failed to read ORB RGB image: {rgb_path}")
                if depth_np is None:
                    raise FileNotFoundError(f"Failed to read ORB depth image: {depth_path}")

                depth_hw = depth_np.shape[:2]
                if rgb_np.shape[:2] != depth_hw:
                    rgb_np = cv2.resize(
                        rgb_np,
                        (depth_hw[1], depth_hw[0]),
                        interpolation=cv2.INTER_AREA,
                    )
                rgb = torch.from_numpy(cv2.cvtColor(rgb_np, cv2.COLOR_BGR2RGB).astype(np.uint8))
                depth = torch.from_numpy(depth_np.astype(np.float32))
                orb_pose = self.orb_estimator.estimate(rgb, depth, timestamp)
            else:
                orb_pose = self.orb_estimator.estimate(
                    batch['rgb'][0],
                    batch['depth'][0],
                    frame_id * 0.033,
                )
        else:
            orb_pose = self.orb_estimator.estimate(
                batch['rgb'][0],
                batch['depth'][0],
                frame_id * 0.033,
            )

        tracking_ok = bool(getattr(self.orb_estimator, 'last_tracking_ok', True))
        tracking_state = getattr(self.orb_estimator, 'last_tracking_state', None)
        valid_pose = (
            orb_pose is not None
            and orb_pose.numel() > 0
            and torch.isfinite(orb_pose).all().item()
            and tracking_ok
        )
        if not valid_pose:
            self.est_c2w_data_orb[frame_id].zero_()
            state_msg = 'unknown' if tracking_state is None else str(tracking_state)
            print(
                f"[ORB] frame {frame_id}: invalid pose "
                f"(tracking_ok={tracking_ok}, state={state_msg}); "
                "fallback to motion model"
            )
            return

        orb_c2w_abs = orb_pose.detach().clone().to(self.device)
        orb_c2w_abs[:3, 1] *= -1
        orb_c2w_abs[:3, 2] *= -1
        orb_c2w_final = orb_c2w_abs
        accepted = True

        if effective_orb_pose_mode == 'relative' and frame_id > 1:
            if self.last_orb_c2w_abs is None:
                print(f"[ORB] frame {frame_id}: no previous ORB pose, use absolute initialization")
            else:
                rel_orb = (
                    self._safe_pose_inverse(self.last_orb_c2w_abs.float())
                    @ orb_c2w_abs.float()
                )
                delta_t = float(torch.linalg.norm(rel_orb[:3, 3]).detach().cpu().item())
                trace = torch.trace(rel_orb[:3, :3])
                cosine = torch.clamp((trace - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6)
                delta_r = float(torch.rad2deg(torch.acos(cosine)).detach().cpu().item())
                large_delta = (
                    (self.orb_delta_trans_thresh > 0 and delta_t > self.orb_delta_trans_thresh)
                    or (
                        self.orb_delta_rot_thresh_deg > 0
                        and delta_r > self.orb_delta_rot_thresh_deg
                    )
                )
                if self.orb_reject_large_delta and large_delta:
                    accepted = False
                    orb_c2w_final = self.predict_current_pose(frame_id).to(self.device).float()
                    print(
                        f"[ORB] reject frame {frame_id}: "
                        f"delta_t={delta_t:.3f}m, delta_R={delta_r:.2f}deg; "
                        "fallback to motion model"
                    )
                else:
                    previous_refined = self.est_c2w_data[frame_id - 1].detach().to(self.device).float()
                    orb_c2w_final = previous_refined @ rel_orb

        if accepted or self.orb_update_last_on_reject:
            self.last_orb_c2w_abs = orb_c2w_abs.detach().clone()
        self.est_c2w_data_orb[frame_id] = orb_c2w_final.detach().clone()

    def update_params(self):
        if self.mapping_idx[0] == self.prev_mapping_idx:
            return

        print('Updating params...')
        # The dataset can own native ORB resources, so keep it detached while
        # the shared neural map is copied across processes.
        src_dataset = getattr(self.share_model, 'dataset', None)
        if src_dataset is not None:
            self.share_model.dataset = None
        try:
            self.model = copy.deepcopy(self.share_model).to(self.device)
        finally:
            if src_dataset is not None:
                self.share_model.dataset = src_dataset
        self.model.set_dataset(self.dataset)
        self.prev_mapping_idx = self.mapping_idx[0].clone()

    def predict_current_pose(self, frame_id):
        """Predict the current pose with a constant-velocity transform."""
        if frame_id <= 0:
            return self.est_c2w_data[0]

        previous_pose = self.est_c2w_data[frame_id - 1].to(self.device)
        if frame_id == 1:
            self.est_c2w_data[frame_id] = previous_pose
            return self.est_c2w_data[frame_id]

        previous_previous_pose = self.est_c2w_data[frame_id - 2].to(self.device)
        delta = previous_pose @ torch.linalg.inv(previous_previous_pose.float())
        self.est_c2w_data[frame_id] = delta @ previous_pose
        return self.est_c2w_data[frame_id]

    def _maybe_save_tracking_visualization(self, batch, idx, iteration, c2w):
        if not self.visualization_enabled or not self.save_tracking_vis:
            return
        if int(idx) <= 0 or int(idx) % self.tracking_vis_freq != 0:
            return
        if int(iteration) % self.tracking_vis_inside_freq != 0:
            return
        rgb, depth = render_model_frame(
            self.model, self.config, self.dataset, self.device, batch, c2w
        )
        save_frame_panel(
            batch,
            rgb,
            depth,
            os.path.join(self.visualization_output, 'tracking_vis'),
            idx,
            iteration,
        )

    def tracking_render(self, batch, frame_id):
        '''
        Tracking camera pose using of the current frame
        前5帧：使用原始CHOW-SLAM tracking逻辑
        第6帧开始：使用ORB估计的位姿作为初始值，进行CHOW-SLAM的精细优化
        Params:
            batch['c2w']: Ground truth camera pose [B, 4, 4]
            batch['rgb']: RGB image [B, H, W, 3]
            batch['depth']: Depth image [B, H, W, 1]
            batch['direction']: Ray direction [B, H, W, 3]
            frame_id: Current frame id (int)
        '''

        c2w_gt = batch['c2w'][0].to(self.device)

        # 检查是否使用ORB模式以及当前帧数
        use_orb_pose = self.config['tracking']['use_orb_pose']

        orb_pose_ready = False
        if use_orb_pose and frame_id > 1:
            orb_init_pose = self.est_c2w_data_orb[frame_id]
            orb_pose_ready = (
                torch.isfinite(orb_init_pose).all().item()
                and torch.any(torch.abs(orb_init_pose) > 1e-8).item()
            )

        if use_orb_pose and frame_id > 1 and orb_pose_ready:
            # 第1帧开始：使用ORB估计的位姿作为初始值（第二阶段优化）
            cur_c2w = self.est_c2w_data_orb[frame_id]
            self.est_c2w_data[frame_id] = cur_c2w
        else:
            if use_orb_pose and frame_id > 1:
                print(f"[ORB] frame {frame_id}: invalid ORB pose, fallback to motion model")
            # 前1帧或非ORB模式：使用原始CHOW-SLAM逻辑
            if self.config['tracking']['iter_point'] > 0:
                cur_c2w = self.est_c2w_data[frame_id]
            else:
                # 使用原始的位姿预测逻辑
                cur_c2w = self.predict_current_pose(frame_id)

        indice = None
        best_sdf_loss = None
        last_tracking_loss = None
        thresh=0

        iW = self.config['tracking']['ignore_edge_W']
        iH = self.config['tracking']['ignore_edge_H']

        cur_rot, cur_trans, pose_optimizer = self.slam.get_pose_param_optim(cur_c2w[None,...], mapping=False)

        # 设置tracking模式和当前帧ID
        self.model.set_tracking_mode(is_tracking=True, frame_id=frame_id)

        # Start tracking
        for i in range(self.config['tracking']['iter']):
            self.global_step += 1
            pose_optimizer.zero_grad()
            c2w_est = self.slam.matrix_from_tensor(cur_rot, cur_trans)
            self._maybe_save_tracking_visualization(batch, frame_id, i, c2w_est)

            # Fix one uniform ray set for the local pose optimisation.
            if indice is None:
                crop_width = self.dataset.W - iW * 2
                indice = self.slam.select_samples(
                    self.dataset.H - iH * 2,
                    crop_width,
                    self.config['tracking']['sample'],
                )
                indice_h = torch.div(indice, crop_width, rounding_mode='trunc')
                indice_w = indice % crop_width
                rays_d_cam = batch['direction'].squeeze(0)[iH:-iH, iW:-iW, :][indice_h, indice_w, :].to(self.device)
            target_s = batch['rgb'].squeeze(0)[iH:-iH, iW:-iW, :][indice_h, indice_w, :].to(self.device)
            target_d = batch['depth'].squeeze(0)[iH:-iH, iW:-iW][indice_h, indice_w].to(self.device).unsqueeze(-1)

            rays_o = c2w_est[...,:3, -1].repeat(self.config['tracking']['sample'], 1)
            rays_d = torch.sum(rays_d_cam[..., None, :] * c2w_est[:, :3, :3], -1)

            ret = self.model.forward(
                rays_o,
                rays_d,
                target_s,
                target_d,
                frame_id=frame_id,
                global_step=self.global_step,
                is_tracking=True,
                skl_iter=i,
                skl_iters=self.config['tracking']['iter'],
            )
            self.rgb = ret['rgb']
            self.depth = ret['depth']
            loss = self.slam.get_loss_from_ret(ret, is_tracking=True)
            loss_value = float(loss.detach().cpu().item())
            last_tracking_loss = loss_value

            if best_sdf_loss is None:
                best_sdf_loss = loss_value
                best_c2w_est = c2w_est.detach()

            with torch.no_grad():
                c2w_est = self.slam.matrix_from_tensor(cur_rot, cur_trans)

                if loss_value < best_sdf_loss:
                    best_sdf_loss = loss_value
                    best_c2w_est = c2w_est.detach()
                    thresh = 0
                else:
                    thresh +=1
            
            if thresh >self.config['tracking']['wait_iters']:
                break

            loss.backward()
            pose_optimizer.step()

        with torch.no_grad():
            last_c2w_est = self.slam.matrix_from_tensor(cur_rot, cur_trans).detach()
        
        if self.config['tracking']['best']:
            # Use the pose with smallest loss
            # 确保best_c2w_est是正确的形状
            if best_c2w_est.dim() == 3:
                pose_to_save = best_c2w_est[0]  # [1, 4, 4] -> [4, 4]
            else:
                pose_to_save = best_c2w_est  # 已经是[4, 4]
            
            self.est_c2w_data[frame_id] = pose_to_save.detach().clone()
            
        else:
            # Use the pose after the last iteration
            # 确保c2w_est是正确的形状
            if last_c2w_est.dim() == 3:
                pose_to_save = last_c2w_est[0]  # [1, 4, 4] -> [4, 4]
            else:
                pose_to_save = last_c2w_est  # 已经是[4, 4]
            
            self.est_c2w_data[frame_id] = pose_to_save.detach().clone()
            
       # Save relative pose of non-keyframes
        if frame_id % self.config['mapping']['keyframe_every'] != 0:
            kf_id = frame_id // self.config['mapping']['keyframe_every']
            kf_frame_id = kf_id * self.config['mapping']['keyframe_every']
            c2w_key = self.est_c2w_data[kf_frame_id]
            c2w_key_f = c2w_key.float()
            inv_key = self._safe_pose_inverse(c2w_key_f)
            delta = self.est_c2w_data[frame_id] @ inv_key
            self.est_c2w_data_rel[frame_id] = delta


        print('{}:Best loss: {}, Last loss:{}, psnr:{}'.format(
                frame_id,
                F.l1_loss(best_c2w_est.to(self.device)[0, :3], c2w_gt[:3]).cpu().item(),
                F.l1_loss(last_c2w_est[0, :3], c2w_gt[:3]).cpu().item(),
                self.slam.psnr.cpu().item(),
            ))
        print(
            f"[TrackingLoss][fid={int(frame_id)}] "
            f"best={float(best_sdf_loss):.6f}, last={float(last_tracking_loss):.6f}"
        )
        if (
            self.tracking_best_loss_data is not None
            and best_sdf_loss is not None
            and np.isfinite(float(best_sdf_loss))
        ):
            self.tracking_best_loss_data[int(frame_id)] = float(best_sdf_loss)
        
        c2w_est_prev = self.est_c2w_data[frame_id-1]
        
        rsdf_loss = ret['rsdf_loss'].cpu().item()

        priority = pose_dist_matrix(self.est_c2w_data[frame_id][None, ...], c2w_est_prev)
        psnr = ret['psnr'].cpu().item()

        tracking_loss_for_kf = last_tracking_loss
        self._enqueue_tracking_loss_keyframe(
            frame_id=frame_id,
            batch=batch,
            priority=priority,
            rsdf_loss=rsdf_loss,
            psnr=psnr,
            tracking_loss=tracking_loss_for_kf,
        )

        self._enqueue_tracking_loss_bundle_adjustment(
            frame_id=frame_id,
            batch=batch,
            priority=priority,
            rsdf_loss=rsdf_loss,
            psnr=psnr,
            tracking_loss=tracking_loss_for_kf,
        )

        # self.slam.prio_buf.add(frame_id,priority.cpu().item())
        # self.slam.prio_buf.sort_inplace()

        return priority.cpu().item(), rsdf_loss, psnr

    def _enqueue_tracking_loss_keyframe(self, frame_id, batch, priority, rsdf_loss, psnr, tracking_loss):
        if tracking_loss is None or not np.isfinite(float(tracking_loss)):
            return False
        if float(tracking_loss) <= self.tracking_loss_keyframe_thresh:
            return False
        if (
            self.tracking_loss_keyframe_min_gap > 0
            and self.last_tracking_loss_kf_id >= 0
            and (int(frame_id) - self.last_tracking_loss_kf_id) < self.tracking_loss_keyframe_min_gap
        ):
            print(
                f"[Keyframe][TrackingLoss] skip frame {int(frame_id)}: "
                f"cooldown gap={int(frame_id) - self.last_tracking_loss_kf_id}/"
                f"{self.tracking_loss_keyframe_min_gap}, "
                f"L={float(tracking_loss):.6f}"
            )
            return False

        try:
            self.kf_queue.put_nowait((
                batch,
                priority,
                rsdf_loss,
                psnr,
                {
                    "source": "tracking_loss",
                    "force": True,
                    "tracking_loss": float(tracking_loss),
                },
            ))
        except pyqueue.Full:
            print(f"[Keyframe][TrackingLoss] queue full, skip frame {int(frame_id)}")
            return False

        self.last_tracking_loss_kf_id = int(frame_id)
        print(
            f"[Keyframe][TrackingLoss] enqueue frame {int(frame_id)}: "
            f"L={float(tracking_loss):.6f} > {self.tracking_loss_keyframe_thresh:.6f}"
        )
        return True

    def _enqueue_tracking_loss_bundle_adjustment(self, frame_id, batch, priority, rsdf_loss, psnr, tracking_loss):
        if self.ba_queue is None:
            return False
        if tracking_loss is None or not np.isfinite(float(tracking_loss)):
            return False
        frame_id = int(frame_id)
        tracking_loss = float(tracking_loss)
        if tracking_loss <= self.tracking_loss_ba_thresh:
            return False

        map_every = int(self.config.get('mapping', {}).get('map_every', 0))
        is_periodic_ba_frame = map_every > 0 and frame_id % map_every == 0
        in_window = (
            self.tracking_loss_ba_window_start_id >= 0
            and frame_id >= self.tracking_loss_ba_window_start_id
            and (frame_id - self.tracking_loss_ba_window_start_id) < self.tracking_loss_ba_window
        )

        enqueue_kind = None
        loss_delta = 0.0
        if not in_window:
            if is_periodic_ba_frame:
                self.tracking_loss_ba_window_start_id = frame_id
                self.tracking_loss_ba_window_base_loss = tracking_loss
                self.tracking_loss_ba_extra_count = 0
                print(
                    f"[BA][TrackingLoss] frame {frame_id} starts window but uses periodic BA: "
                    f"L={tracking_loss:.6f} > {self.tracking_loss_ba_thresh:.6f}, "
                    f"map_every={map_every}"
                )
                return False
            enqueue_kind = "primary"
        else:
            base_loss = self.tracking_loss_ba_window_base_loss
            if base_loss is None or not np.isfinite(float(base_loss)):
                base_loss = tracking_loss
                self.tracking_loss_ba_window_base_loss = tracking_loss
            loss_delta = tracking_loss - float(base_loss)
            if is_periodic_ba_frame:
                print(
                    f"[BA][TrackingLoss] skip frame {frame_id}: periodic BA duplicate, "
                    f"L={tracking_loss:.6f}, base={float(base_loss):.6f}, "
                    f"delta={loss_delta:.6f}"
                )
                return False
            if self.tracking_loss_ba_extra_count >= self.tracking_loss_ba_extra_max:
                print(
                    f"[BA][TrackingLoss][EXTRA] skip frame {frame_id}: "
                    f"extra BA quota used in current {self.tracking_loss_ba_window}-frame window "
                    f"({self.tracking_loss_ba_extra_count}/{self.tracking_loss_ba_extra_max}), "
                    f"L={tracking_loss:.6f}, base={float(base_loss):.6f}, "
                    f"delta={loss_delta:.6f}"
                )
                return False
            if loss_delta <= self.tracking_loss_ba_extra_delta:
                print(
                    f"[BA][TrackingLoss][EXTRA] skip frame {frame_id}: delta {loss_delta:.6f} <= "
                    f"{self.tracking_loss_ba_extra_delta:.6f}, "
                    f"L={tracking_loss:.6f}, base={float(base_loss):.6f}"
                )
                return False
            enqueue_kind = "extra"

        if enqueue_kind is None:
            print(
                f"[BA][TrackingLoss] skip frame {frame_id}: no enqueue kind, "
                f"L={tracking_loss:.6f}"
            )
            return False

        request = {
            "frame_id": frame_id,
            "batch": batch,
            "tracking_loss": tracking_loss,
            "priority": float(priority.detach().cpu().item()) if torch.is_tensor(priority) else float(priority),
            "rsdf_loss": float(rsdf_loss),
            "psnr": float(psnr),
        }
        try:
            self.ba_queue.put_nowait(request)
        except pyqueue.Full:
            print(f"[BA][TrackingLoss] queue full, skip frame {frame_id}")
            return False

        if enqueue_kind == "primary":
            self.tracking_loss_ba_window_start_id = frame_id
            self.tracking_loss_ba_window_base_loss = tracking_loss
            self.tracking_loss_ba_extra_count = 0
        elif enqueue_kind == "extra":
            self.tracking_loss_ba_extra_count += 1

        self.last_tracking_loss_ba_id = frame_id
        if enqueue_kind == "primary":
            print(
                f"[BA][TrackingLoss][PRIMARY] enqueue frame {frame_id}: "
                f"L={tracking_loss:.6f} > {self.tracking_loss_ba_thresh:.6f}, "
                f"start {self.tracking_loss_ba_window}-frame window, "
                f"base={float(self.tracking_loss_ba_window_base_loss):.6f}, "
                f"extra={self.tracking_loss_ba_extra_count}/{self.tracking_loss_ba_extra_max}"
            )
        else:
            print(
                f"[BA][TrackingLoss][EXTRA] enqueue second BA frame {frame_id}: "
                f"L={tracking_loss:.6f}, "
                f"base_frame={self.tracking_loss_ba_window_start_id}, "
                f"base={float(self.tracking_loss_ba_window_base_loss):.6f}, "
                f"delta={loss_delta:.6f} > {self.tracking_loss_ba_extra_delta:.6f}, "
                f"extra={self.tracking_loss_ba_extra_count}/{self.tracking_loss_ba_extra_max}"
            )
        return True

    def run(self):
        # profiling code
        # import cProfile, pstats, io
        # from pstats import SortKey
        # pr = cProfile.Profile()
        # pr.enable()
        # do something
        # from torch.profiler import profile, record_function, ProfilerActivity
        # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        #     with record_function("slam"):


        for idx, batch in tqdm(enumerate(self.data_loader)):
            
            # Visualisation
            if self.config['mesh']['visualisation']:
                rgb = cv2.cvtColor(batch["rgb"].squeeze().cpu().numpy(), cv2.COLOR_BGR2RGB)
                raw_depth = batch["depth"]
                mask = (raw_depth >= self.config["cam"]["depth_trunc"]).squeeze(0)
                depth_colormap = colormap_image(batch["depth"])
                depth_colormap[:, mask] = 255.
                depth_colormap = depth_colormap.permute(1, 2, 0).cpu().numpy()
                image = np.hstack((rgb, depth_colormap))
                cv2.namedWindow('RGB-D'.format(idx), cv2.WINDOW_AUTOSIZE)
                cv2.imshow('RGB-D'.format(idx), image)
                key = cv2.waitKey(1)
            
            use_orb_pose = self.config['tracking']['use_orb_pose']

            if idx == 0:
                if use_orb_pose:
                    self.orb_tracking_render(batch, idx)  # 第一阶段：ORB位姿估计
                continue
            
            threshold = idx - self.config['mapping']['map_every'] - self.config['mapping']['map_every'] // 2
            while self.mapping_idx[0] < threshold:
                time.sleep(0.1)

            self.update_params()
            
            if use_orb_pose:
                self.orb_tracking_render(batch, idx)  # 第一阶段：ORB位姿估计
                priority, rsdf_loss, psnr = self.tracking_render(batch, idx)      # 第二阶段：CHOW-SLAM精细优化
            else:
                priority, rsdf_loss, psnr = self.tracking_render(batch, idx)  # 原始CHOW-SLAM tracking


            self.tracking_idx[0] = idx


        print('tracking finished') 

        if self.stop_event is not None:
            print('Notifying mapper to stop...')
            self.stop_event.set()
            return

        
        # pr.disable()
        # s = io.StringIO()
        # sortby = SortKey.TIME
        # ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
        # ps.print_stats()
        # print(s.getvalue())
        #print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=100))
