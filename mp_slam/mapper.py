# Use dataset object

import torch
import torch.optim as optim
import time
import os
import copy
import shutil
import numpy as np
import queue as pyqueue

from model.utils import pose_dist_matrix,get_samples
from model.cull_mesh import cull_mesh, cull_mesh_chowslam
from datasets.dataset import get_dataset
from tools.frame_visualizer import render_model_frame, save_frame_panel

class Mapper():
    def __init__(self, config, slam_ctx, kf_queue=None, ba_queue=None, stop_event=None) -> None:
        """
        Args:
            config:   plain config dict (picklable).
            slam_ctx: _SlamCtx shared with the subprocesses.
                      When called from _mapping_proc(), this is a _SlamCtx;
                      Mapper and Tracker access the same shared fields through
                      this context.
        """
        self.config = config
        self.slam = slam_ctx            # kept as self.slam so all self.slam.* calls work
        self.model = slam_ctx.model
        self.tracking_idx = slam_ctx.tracking_idx
        self.mapping_idx = slam_ctx.mapping_idx
        self.mapping_first_frame = slam_ctx.mapping_first_frame
        self.keyframe = slam_ctx.keyframeDatabase
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.global_step = 0
        mapping_cfg = self.config.get('mapping', {})
        self.tracking_loss_ba_max_per_cycle = 1
        self.ba_queue = ba_queue if ba_queue is not None else getattr(slam_ctx, 'ba_queue', None)

        self.est_c2w_data = slam_ctx.est_c2w_data
        self.est_c2w_data_rel = slam_ctx.est_c2w_data_rel
        self.tracking_best_loss_data = getattr(slam_ctx, 'tracking_best_loss_data', None)

        # Build the dataset inside the mapping subprocess.
        self.dataset = get_dataset(config)
        self.model.set_dataset(self.dataset)

        # Rebuild optimizer from the state dict that was serialised in _SlamCtx
        self.map_optimizer = self._build_optimizer()
        opt_state = getattr(slam_ctx, 'map_optimizer_state', None)
        if opt_state is not None:
            try:
                self.map_optimizer.load_state_dict(opt_state)
            except Exception:
                pass  # first run: state dict may be empty/mismatched; continue

        output_dir = os.path.join(self.config['data']['output'], self.config['data']['exp_name'])
        self.visualization_cfg = self.config.get('visualization', {})
        self.visualization_enabled = bool(self.visualization_cfg.get('enable', False))
        self.visualization_output = (
            self.visualization_cfg.get('output') or os.path.join(output_dir, 'vis')
        )
        self._visualization_mesh_ids = set()
        self._visualization_ckpt_ids = set()
        self.save_mapping_vis = bool(self.visualization_cfg.get('save_mapping_vis', False))
        self.mapping_vis_freq = max(1, int(self.visualization_cfg.get('mapping_vis_freq', 50)))
        self.mapping_vis_inside_freq = max(
            1, int(self.visualization_cfg.get('mapping_vis_inside_freq', 30))
        )
        self.kf_queue = kf_queue if kf_queue is not None else slam_ctx.kf_queue

        self.stop_event = stop_event if stop_event is not None else slam_ctx.stop_event

        self.reprojection_keyframe_overlap_threshold = float(
            mapping_cfg.get('reprojection_keyframe_overlap_threshold', 0.8)
        )
        self.reprojection_keyframe_edge = max(
            0, int(mapping_cfg.get('reprojection_keyframe_edge', 0))
        )

    def _build_optimizer(self):
        trainable_parameters = self.model.get_params(self.config['mapping']['lr_decoder'])
        return optim.Adam(trainable_parameters, betas=(0.9, 0.99))

    def _save_visualization_checkpoint(self, idx):
        ckpt_dir = os.path.join(self.visualization_output, 'ckpts')
        os.makedirs(ckpt_dir, exist_ok=True)
        save_dict = {
            'gt_c2w_list': self.slam.pose_gt.detach().cpu().clone(),
            'estimate_c2w_list': self.est_c2w_data.detach().cpu().clone(),
            'idx': torch.tensor(int(idx)),
        }
        if self.visualization_cfg.get('save_model', False):
            save_dict['model'] = {
                key: value.detach().cpu().clone()
                for key, value in self.model.state_dict().items()
            }
        save_path = os.path.join(ckpt_dir, f'{idx:05d}.tar')
        torch.save(save_dict, save_path, _use_new_zipfile_serialization=False)
        print(f'[Visualizer] Saved pose checkpoint at {save_path}')

    def _maybe_save_mapping_visualization(self, batch, idx, iteration, c2w):
        if not self.visualization_enabled or not self.save_mapping_vis:
            return
        if int(idx) <= 0 or int(idx) % self.mapping_vis_freq != 0:
            return
        if int(iteration) % self.mapping_vis_inside_freq != 0:
            return
        rgb, depth = render_model_frame(
            self.model, self.config, self.dataset, self.device, batch, c2w
        )
        save_frame_panel(
            batch,
            rgb,
            depth,
            os.path.join(self.visualization_output, 'mapping_vis'),
            idx,
            iteration,
        )

    def _save_visualization_outputs(self, idx, force=False):
        """Optionally save NICE-SLAM-style viewer artifacts independently."""
        if not self.visualization_enabled:
            return
        idx = int(idx)
        if idx <= 0:
            return

        save_mesh = bool(self.visualization_cfg.get('save_mesh', True))
        mesh_freq = max(1, int(self.visualization_cfg.get('mesh_freq', 50)))
        should_save_mesh = force or (
            idx not in self._visualization_mesh_ids and idx % mesh_freq == 0
        )
        if save_mesh and should_save_mesh:
            mesh_dir = os.path.join(self.visualization_output, 'mesh')
            if force:
                voxel_size = float(self.visualization_cfg.get(
                    'voxel_final', self.config['mesh'].get('voxel_final', 0.02)
                ))
            else:
                voxel_size = float(self.visualization_cfg.get(
                    'voxel_eval',
                    self.visualization_cfg.get(
                        'voxel_size', self.config['mesh'].get('voxel_eval', 0.05)
                    ),
                ))
            mesh_out_file = self.slam.save_mesh(idx, voxel_size=voxel_size, mesh_dir=mesh_dir)
            presentation_mesh = mesh_out_file
            raw_mesh_for_assets = mesh_out_file
            cull_final_only = bool(
                self.visualization_cfg.get('cull_mesh_final_only', False)
            )
            should_cull_mesh = bool(
                self.visualization_cfg.get('cull_mesh', True)
            ) and (force or not cull_final_only)
            if mesh_out_file and should_cull_mesh:
                keep_unculled = bool(self.visualization_cfg.get('keep_unculled', False))
                asset_source = str(
                    self.visualization_cfg.get('final_mesh_asset_source', 'presentation')
                ).lower()
                if (
                    force
                    and not keep_unculled
                    and asset_source in ('raw', 'unculled', 'original')
                    and self.visualization_cfg.get('save_final_mesh_assets', False)
                ):
                    raw_mesh_for_assets = mesh_out_file.replace('_mesh.ply', '_mesh_raw.ply')
                    shutil.copy2(mesh_out_file, raw_mesh_for_assets)
                cull_output = None if keep_unculled else mesh_out_file
                strategy = str(
                    self.visualization_cfg.get('cull_strategy', 'observed_depth')
                ).lower()
                use_gt_pose = bool(self.visualization_cfg.get('gt_pose', False))
                pose_list = None if use_gt_pose else self.est_c2w_data[:idx + 1]
                if strategy in ('chowslam_virtual', 'virtual_cameras'):
                    presentation_mesh = cull_mesh_chowslam(
                        mesh_out_file,
                        self.config,
                        self.dataset,
                        output_file=cull_output,
                        estimate_c2w_list=pose_list,
                        max_frames=idx + 1,
                        remove_occlusion=self.visualization_cfg.get(
                            'remove_occlusion', True
                        ),
                        virtual_cameras=self.visualization_cfg.get(
                            'virtual_cameras', True
                        ),
                        virt_cam_path=self.visualization_cfg.get('virt_cam_path'),
                        skip=self.visualization_cfg.get('cull_skip', 2),
                        eps=self.visualization_cfg.get('cull_eps', 0.03),
                        th_obs=self.visualization_cfg.get('cull_th_obs', 0),
                        platform=self.visualization_cfg.get('opengl_platform', 'egl'),
                    )
                else:
                    cull_cfg = copy.deepcopy(self.config)
                    cull_cfg.setdefault('mesh', {})['eval_rec'] = bool(
                        self.visualization_cfg.get('observed_only', True)
                    )
                    presentation_mesh = cull_mesh(
                        mesh_out_file,
                        cull_cfg,
                        self.dataset,
                        self.device,
                        estimate_c2w_list=pose_list,
                        output_file=cull_output,
                    )
            self._visualization_mesh_ids.add(idx)

        save_ckpt = bool(self.visualization_cfg.get('save_ckpt', True))
        ckpt_freq = max(1, int(self.visualization_cfg.get('ckpt_freq', 500)))
        if save_ckpt and idx not in self._visualization_ckpt_ids and (force or idx % ckpt_freq == 0):
            self._save_visualization_checkpoint(idx)
            self._visualization_ckpt_ids.add(idx)

    @staticmethod
    def _frame_tensor(tensor):
        if not torch.is_tensor(tensor):
            tensor = torch.as_tensor(tensor)
        if tensor.dim() > 0 and tensor.shape[0] == 1:
            tensor = tensor.squeeze(0)
        return tensor

    @staticmethod
    def _dedup_keep_order(indices):
        seen = set()
        ordered = []
        for idx in indices:
            if idx in seen:
                continue
            seen.add(idx)
            ordered.append(int(idx))
        return ordered

    @staticmethod
    def _sample_uniform_slots(pool, count):
        pool = sorted([int(s) for s in pool])
        count = min(max(0, int(count)), len(pool))
        if count <= 0:
            return []
        if count >= len(pool):
            return pool
        if count == 1:
            return [pool[0]]
        idxs = np.linspace(0, len(pool) - 1, count)
        return [pool[int(round(i))] for i in idxs]

    def pose_distance_threshold(self, threshold, kf_ids_list=None, reference_pose=None):
        """Return keyframes within an L-infinity distance of the current view."""
        if kf_ids_list is None:
            kf_ids_list = self.keyframe.frame_ids
        if len(kf_ids_list) == 0:
            return []

        if reference_pose is None:
            reference_pose = self.est_c2w_data[int(self.mapping_idx[0])]
        reference_pose = reference_pose.to(self.device)
        if reference_pose.dim() == 3:
            reference_pose = reference_pose[0]
        reference_translation = reference_pose[:3, 3]

        result = []
        for frame_id in kf_ids_list:
            pose = self.est_c2w_data[int(frame_id)].to(self.device)
            distance = torch.max(torch.abs(pose[:3, 3] - reference_translation))
            result.append(bool((distance <= float(threshold)).item()))
        return result


    def _reprojection_overlap_ratio(self, batch, cur_c2w, ref_c2w):
        """Measure current-to-reference visible overlap for keyframe insertion."""
        device = self.device
        H, W = int(self.dataset.H), int(self.dataset.W)
        fx, fy = float(self.dataset.fx), float(self.dataset.fy)
        cx, cy = float(self.dataset.cx), float(self.dataset.cy)

        depth = self._frame_tensor(batch['depth']).to(device).float()
        if depth.dim() == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        elif depth.dim() == 3:
            depth = depth[0]

        num_samples = min(max(1, int(self.config['mapping']['sample'])), H * W)
        _, idx_w, idx_h = get_samples(
            int(num_samples),
            0, 0,
            W, H,
            is_tracking=False,
        )
        idx_w = idx_w.to(device).long()
        idx_h = idx_h.to(device).long()
        sample_depth = depth[idx_h, idx_w].reshape(-1)
        valid = torch.isfinite(sample_depth) & (sample_depth > 0)
        if not torch.any(valid):
            return None, 0

        idx_w = idx_w[valid].float()
        idx_h = idx_h[valid].float()
        sample_depth = sample_depth[valid]
        cur_c2w = cur_c2w.to(device).float()
        ref_c2w = ref_c2w.to(device).float()
        if cur_c2w.dim() == 3:
            cur_c2w = cur_c2w[0]
        if ref_c2w.dim() == 3:
            ref_c2w = ref_c2w[0]

        pts_cam = torch.stack(
            [
                (idx_w - cx) / fx * sample_depth,
                -(idx_h - cy) / fy * sample_depth,
                -sample_depth,
            ],
            dim=-1,
        )
        pts_world = torch.sum(pts_cam[..., None, :] * cur_c2w[:3, :3], -1) + cur_c2w[:3, -1]
        ones = torch.ones((pts_world.shape[0], 1), device=device, dtype=pts_world.dtype)
        pts_world_h = torch.cat([pts_world, ones], dim=-1)
        pts_ref = (torch.inverse(ref_c2w) @ pts_world_h.t()).t()[:, :3]
        pts_ref[:, 0] *= -1

        K = torch.tensor(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            device=device,
            dtype=pts_ref.dtype,
        )
        projected = (K @ pts_ref.t()).t()
        z = projected[:, 2]
        uv = projected[:, :2] / (z[:, None] + 1e-5)
        edge = min(self.reprojection_keyframe_edge, max(0, (min(H, W) - 2) // 2))
        inside = (
            (uv[:, 0] > edge)
            & (uv[:, 0] < W - edge)
            & (uv[:, 1] > edge)
            & (uv[:, 1] < H - edge)
            & (z < 0)
        )
        return float(inside.float().mean().detach().cpu().item()), int(sample_depth.shape[0])

    def _tracking_best_loss_for_frame(self, frame_id):
        if self.tracking_best_loss_data is None:
            return None
        value = float(self.tracking_best_loss_data[int(frame_id)].detach().cpu().item())
        return value if np.isfinite(value) else None


    def keyframe_selection_overlap(
        self,
        gt_depth,
        c2w,
        num_keyframes,
        num_samples=8,
        num_rays=50,
        kf_ids_list=None,
        use_reproj_depth=False,
        select_top=False,
        edge=None,
        local_within_drift=True,
        loop_random_top=False,
        loop_top_pool_size=None,
        mix_top_random=False,
        mix_top_ratio=0.4,
        mix_random_pool_factor=2,
        return_stats=False,
    ):
        """
        Select overlapping keyframes to the current camera observation.

        Returned values are local slots in kf_ids_list, not raw frame ids.
        """
        device = self.device
        H, W = int(self.dataset.H), int(self.dataset.W)
        fx, fy = float(self.dataset.fx), float(self.dataset.fy)
        cx, cy = float(self.dataset.cx), float(self.dataset.cy)

        def _finish(selected_slots, stats):
            selected_slots = [int(s) for s in selected_slots]
            if return_stats:
                return selected_slots, stats
            return selected_slots

        def _empty_stats(mode='empty'):
            return {
                "num_project_slots": 0,
                "num_positive": 0,
                "top_counts": [],
                "selected_top": [],
                "selected_rand": [],
                "selection_mode": mode,
            }

        if kf_ids_list is None:
            kf_ids_list = self.keyframe.frame_ids
        if len(kf_ids_list) == 0 or num_keyframes <= 0:
            return _finish([], _empty_stats())

        if c2w.dim() == 3:
            c2w = c2w[0]
        c2w = c2w.to(device)
        if c2w.shape[0] == 3:
            c2w_4x4 = torch.eye(4, device=device, dtype=c2w.dtype)
            c2w_4x4[:3, :] = c2w
            c2w = c2w_4x4

        gt_depth = gt_depth.to(device)
        if gt_depth.dim() == 4:
            gt_depth = gt_depth[0]
        if gt_depth.dim() == 3 and gt_depth.shape[-1] == 1:
            gt_depth = gt_depth[..., 0]
        elif gt_depth.dim() == 3:
            gt_depth = gt_depth[0]

        if use_reproj_depth:
            _, idx_w, idx_h = get_samples(
                int(num_rays),
                0, 0,
                W, H,
                is_tracking=False
            )
            idx_w = idx_w.to(device)
            idx_h = idx_h.to(device)

            sample_depth = gt_depth[idx_h, idx_w].reshape(-1, 1)
            nonzero_depth = sample_depth[:, 0] > 0
            if nonzero_depth.sum().item() == 0:
                return _finish([], _empty_stats('no_depth'))

            idx_w = idx_w[nonzero_depth]
            idx_h = idx_h[nonzero_depth]
            sample_depth = sample_depth[nonzero_depth]
            idx_h_f = idx_h.float()
            idx_w_f = idx_w.float()

            # LCP-Fusion style: back-project one surface point D(q_c) K^-1 q_c
            # for each sampled nonzero-depth pixel.
            depth_vals = sample_depth[:, 0]
            pts_cam = torch.stack(
                [
                    (idx_w_f - cx) / fx * depth_vals,
                    -(idx_h_f - cy) / fy * depth_vals,
                    -depth_vals,
                ],
                dim=-1
            )
            pts = torch.sum(pts_cam[..., None, :] * c2w[:3, :3], -1) + c2w[:3, -1]
            pts = pts.reshape(1, -1, 3)
        else:
            _, idx_w, idx_h = get_samples(
                int(num_rays),
                0, 0,
                W, H,
                is_tracking=False,
            )
            idx_w = idx_w.to(device)
            idx_h = idx_h.to(device)

            sample_depth = gt_depth[idx_h, idx_w].reshape(-1, 1)
            nonzero_depth = sample_depth[:, 0] > 0
            if nonzero_depth.sum().item() == 0:
                return _finish([], _empty_stats('no_depth'))

            idx_w = idx_w[nonzero_depth].float()
            idx_h = idx_h[nonzero_depth].float()
            sample_depth = sample_depth[nonzero_depth]
            rays_d_cam = torch.stack(
                [(idx_w - cx) / fx, -(idx_h - cy) / fy, -torch.ones_like(idx_w)],
                dim=-1,
            )
            rays_d = torch.sum(rays_d_cam[..., None, :] * c2w[:3, :3], -1)
            rays_o = c2w[:3, -1].expand_as(rays_d)

            sample_depth = sample_depth.repeat(1, int(num_samples))
            t_vals = torch.linspace(0., 1., steps=int(num_samples), device=device)
            near = sample_depth * 0.8
            far = sample_depth + 0.5
            z_vals = near * (1. - t_vals) + far * t_vals
            pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., :, None]
            pts = pts.reshape(1, -1, 3)

        if local_within_drift:
            result = self.pose_distance_threshold(
                self.config['mapping']['max_drift'], kf_ids_list, reference_pose=c2w
            )
            candidate_slots = [i for i, keep in enumerate(result) if keep]
            if len(candidate_slots) == 0:
                candidate_slots = list(range(len(kf_ids_list)))
        else:
            candidate_slots = list(range(len(kf_ids_list)))
        # Reserve the most recent keyframes as temporal anchors.
        project_slots = candidate_slots[:-2]
        if len(project_slots) == 0:
            return _finish([], _empty_stats('no_project_slots'))

        keyframes_c2ws = torch.stack(
            [self.est_c2w_data[int(kf_ids_list[i])].to(device) for i in project_slots],
            dim=0
        )
        w2cs = torch.inverse(keyframes_c2ws)

        ones = torch.ones_like(pts[..., 0], device=device).reshape(1, -1, 1)
        homo_pts = torch.cat([pts, ones], dim=-1).reshape(1, -1, 4, 1).expand(w2cs.shape[0], -1, -1, -1)
        w2cs_exp = w2cs.unsqueeze(1).expand(-1, homo_pts.shape[1], -1, -1)
        cam_cords_homo = w2cs_exp @ homo_pts
        cam_cords = cam_cords_homo[:, :, :3]

        K = torch.tensor([[fx, .0, cx], [.0, fy, cy], [.0, .0, 1.0]], device=device).reshape(3, 3)
        cam_cords[:, :, 0] *= -1
        uv = K @ cam_cords
        z = uv[:, :, -1:] + 1e-5
        uv = uv[:, :, :2] / z
        edge = 20 if edge is None else int(edge)
        max_edge = max(0, (min(H, W) - 2) // 2)
        edge = min(max(edge, 0), max_edge)
        mask = (uv[:, :, 0] < W - edge) * (uv[:, :, 0] > edge) * \
               (uv[:, :, 1] < H - edge) * (uv[:, :, 1] > edge)
        mask = mask & (z[:, :, 0] < 0)
        mask = mask.squeeze(-1)
        counts_inside = mask.sum(dim=1)
        percent_inside = mask.sum(dim=1) / uv.shape[1]

        selected_keyframes = torch.nonzero(percent_inside).squeeze(-1)
        if selected_keyframes.numel() == 0:
            return _finish([], {
                "num_project_slots": int(len(project_slots)),
                "num_positive": 0,
                "top_counts": [],
                "selected_top": [],
                "selected_rand": [],
                "selection_mode": "none",
            })

        selected_counts = counts_inside[selected_keyframes]
        order = torch.argsort(selected_counts, descending=True)
        ranked = selected_keyframes[order].detach().cpu().tolist()
        ranked_counts = selected_counts[order].detach().cpu().tolist()
        ranked_slots = [int(project_slots[int(i)]) for i in ranked]
        ranked_pairs = [
            (int(project_slots[int(i)]), int(c))
            for i, c in zip(ranked, ranked_counts)
        ]

        selected_top_slots = []
        selected_rand_slots = []
        selection_mode = "random"
        num_keyframes = int(num_keyframes)

        if mix_top_random:
            selection_mode = "mix_top_random"
            top_quota = int(round(float(num_keyframes) * float(mix_top_ratio)))
            top_quota = max(1, min(num_keyframes, top_quota))
            top_project = ranked[:min(top_quota, len(ranked))]
            selected_top_slots = [int(project_slots[int(i)]) for i in top_project]

            rand_quota = max(0, num_keyframes - len(selected_top_slots))
            selected_top_project_set = set(int(i) for i in top_project)
            pool_size = max(num_keyframes, int(mix_random_pool_factor) * num_keyframes)
            pool_project = [
                int(i) for i in ranked[top_quota:min(pool_size, len(ranked))]
                if int(i) not in selected_top_project_set
            ]
            if len(pool_project) < rand_quota:
                in_pool = set(pool_project)
                supplement = [
                    int(i) for i in ranked
                    if int(i) not in selected_top_project_set and int(i) not in in_pool
                ]
                pool_project.extend(supplement)

            if rand_quota > 0 and len(pool_project) > 0:
                rand_quota = min(rand_quota, len(pool_project))
                perm = np.random.permutation(np.arange(len(pool_project)))[:rand_quota]
                selected_rand_slots = [int(project_slots[pool_project[int(i)]]) for i in perm]
            selected_slots = self._dedup_keep_order(selected_top_slots + selected_rand_slots)
        elif select_top or loop_random_top:
            ranked_tensor = selected_keyframes[order]
            if loop_random_top:
                selection_mode = "loop_random_top"
                top_pool_size = int(loop_top_pool_size) if loop_top_pool_size is not None else 4 * num_keyframes
                top_pool_size = max(num_keyframes, top_pool_size)
                ranked_tensor = ranked_tensor[:min(top_pool_size, ranked_tensor.shape[0])]
                rnd_inds = torch.randperm(ranked_tensor.shape[0], device=device)
                selected_tensor = ranked_tensor[rnd_inds[:num_keyframes]]
                selected_rand_slots = [int(project_slots[int(i)]) for i in selected_tensor.detach().cpu().tolist()]
            else:
                selection_mode = "top"
                selected_tensor = ranked_tensor[:num_keyframes]
                selected_top_slots = [int(project_slots[int(i)]) for i in selected_tensor.detach().cpu().tolist()]
            selected_slots = self._dedup_keep_order(selected_top_slots + selected_rand_slots)
        else:
            rnd_inds = torch.randperm(selected_keyframes.shape[0], device=device)
            selected_tensor = selected_keyframes[rnd_inds[:num_keyframes]]
            selected_rand_slots = [int(project_slots[int(i)]) for i in selected_tensor.detach().cpu().tolist()]
            selected_slots = self._dedup_keep_order(selected_rand_slots)

        stats = {
            "num_project_slots": int(len(project_slots)),
            "num_positive": int(len(ranked_slots)),
            "top_counts": ranked_pairs[:min(16, len(ranked_pairs))],
            "selected_top": [int(s) for s in selected_top_slots],
            "selected_rand": [int(s) for s in selected_rand_slots],
            "selection_mode": selection_mode,
        }
        return _finish(selected_slots, stats)









    def first_frame_mapping(self, batch, n_iters=100):
        '''
        First frame mapping
        Params:
            batch['c2w']: [1, 4, 4]
            batch['rgb']: [1, H, W, 3]
            batch['depth']: [1, H, W, 1]
            batch['direction']: [1, H, W, 3]
        Returns:
            ret: dict
            loss: float
        
        '''
        print('First frame mapping...')
        if batch['frame_id'] != 0:
            raise ValueError('First frame mapping must be the first frame!')
        
        # 设置第0帧的frame_id
        self.model.set_tracking_mode(is_tracking=False, frame_id=0)
        
        c2w = batch['c2w'].to(self.device)
        self.est_c2w_data[0] = c2w
        self.est_c2w_data_rel[0] = c2w

        self.model.train()

        # Training
        for i in range(n_iters):
            self.map_optimizer.zero_grad()

            indice = self.slam.select_samples(
                self.dataset.H,
                self.dataset.W,
                self.config['mapping']['first_frame_sample'],
            )
            indice_h = torch.div(indice, self.dataset.W, rounding_mode='trunc')
            indice_w = indice % self.dataset.W
            direction = batch['direction'].squeeze(0)
            rgb = batch['rgb'].squeeze(0)
            depth = batch['depth'].squeeze(0)
            rays_d_cam = direction[indice_h, indice_w, :].to(self.device)
            target_s = rgb[indice_h, indice_w, :].to(self.device)
            target_d = depth[indice_h, indice_w].to(self.device).unsqueeze(-1)


            rays_o = c2w[None, :3, -1].repeat(self.config['mapping']['first_frame_sample'], 1)
            rays_d = torch.sum(rays_d_cam[..., None, :] * c2w[:3, :3], -1)

            # The first frame initializes the local representation directly.
            ret = self.model.forward(
                rays_o.to(self.device), rays_d.to(self.device), target_s, target_d,
                global_step=self.global_step,
                is_tracking=False,
                skl_iter=i,
                skl_iters=n_iters,
            )
            loss = self.slam.get_loss_from_ret(ret)
            loss.backward()
            self.map_optimizer.step()
        
        rsdf_loss = ret['rsdf_loss'].cpu().item()
        print(f'First frame rsdf loss: {rsdf_loss}')
        
        self.keyframe.add_keyframe(
            batch,
            filter_depth=self.config['mapping']['filter_depth'],
            rsdf_loss=rsdf_loss,
            tracking_best_loss=self._tracking_best_loss_for_frame(0),
        )
        # if self.config['mapping']['first_mesh']:
        #     self.slam.save_mesh(0)
        
        print('First frame mapping done')
        self.mapping_first_frame[0] = 1
        return ret, loss

    def global_BA(self, batch, cur_frame_id):
        '''
        Global bundle adjustment that includes all the keyframes and the current frame
        Params:
            batch['c2w']: ground truth camera pose [1, 4, 4]
            batch['rgb']: rgb image [1, H, W, 3]
            batch['depth']: depth image [1, H, W, 1]
            batch['direction']: view direction [1, H, W, 3]
            cur_frame_id: current frame id
        '''
        # 设置mapping模式和当前帧ID
        self.model.set_tracking_mode(is_tracking=False, frame_id=cur_frame_id)
        
        pose_optimizer = None

        priority = torch.tensor(0.0)

        # # all the KF poses: 0, 5, 10, ...
        # poses = torch.stack([self.est_c2w_data[i] for i in range(0, cur_frame_id, self.config['mapping']['keyframe_every'])])

        # Keep the full keyframe list; overlap-window filtering is applied below.
        kf_ids_db = list(self.keyframe.frame_ids)  # e.g. [0, 5, 11, 17, ...]
        # Triggered BA inserts its current keyframe first. Exclude that slot
        # from the historical branch so the same frame is not sampled twice.
        kf_pairs = [
            (int(fid), int(slot))
            for slot, fid in enumerate(kf_ids_db)
            if int(fid) != int(cur_frame_id)
        ]
        if len(kf_pairs) == 0:
            kf_pairs = [(int(fid), int(slot)) for slot, fid in enumerate(kf_ids_db)]
        kf_ids_list_full = [fid for fid, _ in kf_pairs]
        kf_db_slots_full = [slot for _, slot in kf_pairs]
        kf_ids_list = kf_ids_list_full
        kf_db_slots = kf_db_slots_full
        poses        = torch.stack([ self.est_c2w_data[i]
                                    for i in kf_ids_list ]).to(self.device)  # (N_kf,4,4)
        
        # 记录这些姿态对应的帧号；优化完后要写回
        frame_ids_all = torch.as_tensor(kf_ids_list, device=self.device)

        # # # frame ids for all KFs, used for update poses after optimization
        # frame_ids_all = torch.tensor(list(range(0, cur_frame_id, self.config['mapping']['keyframe_every'])))

        current_pose = self.est_c2w_data[cur_frame_id][None, ...].to(self.device)
        poses_fixed = poses.detach().clone()
        optim_kf_indices = []
        window_pack = {
            "recent": [],
            "mid": [],
            "global": [0] if len(kf_ids_list) > 0 else [],
            "all": list(range(len(kf_ids_list))),
            "optim": list(range(1, len(kf_ids_list))),
        }
        if len(kf_ids_list) >= 2:
            overlap_window_size = int(self.config['mapping'].get('overlap_window_size', 4))
            overlap_window_size = max(1, overlap_window_size)
            include_recent = bool(self.config['mapping'].get('overlap_window_include_recent', True))
            recent_num = max(0, int(self.config['mapping'].get('overlap_window_recent_num', 2)))
            last_recent = (
                list(range(max(0, len(kf_ids_list) - recent_num), len(kf_ids_list)))
                if include_recent and recent_num > 0 else []
            )
            remaining = max(1, overlap_window_size - len(last_recent))
            local_quota = max(1, remaining // 2)
            history_quota = max(0, remaining - local_quota)
            use_overlap_reproj_depth = bool(self.config['mapping'].get('overlap_window_use_reproj_depth', True))
            overlap_ret = self.keyframe_selection_overlap(
                batch['depth'],
                current_pose[0],
                local_quota,
                num_samples=int(self.config['mapping'].get('overlap_num_samples', 8)),
                num_rays=int(self.config['mapping'].get(
                    'overlap_window_num_samples',
                    self.config['mapping'].get('overlap_num_rays', 50),
                )) if use_overlap_reproj_depth else int(self.config['mapping'].get('overlap_num_rays', 50)),
                kf_ids_list=kf_ids_list,
                use_reproj_depth=use_overlap_reproj_depth,
                select_top=bool(self.config['mapping'].get('overlap_window_select_top', True)),
                edge=int(self.config['mapping'].get('overlap_window_edge', 20)),
                local_within_drift=bool(
                    self.config['mapping'].get('overlap_window_local_within_drift', True)
                ),
                loop_random_top=bool(self.config['mapping'].get('overlap_window_loop_random_top', False)),
                loop_top_pool_size=2 * overlap_window_size,
                mix_top_random=bool(self.config['mapping'].get('overlap_window_mix_top_random', False)),
                mix_top_ratio=float(self.config['mapping'].get('overlap_window_mix_top_ratio', 0.4)),
                mix_random_pool_factor=int(self.config['mapping'].get('overlap_window_mix_random_pool_factor', 2)),
                return_stats=True,
            )
            if isinstance(overlap_ret, tuple) and len(overlap_ret) == 2:
                local_slots, overlap_stats = overlap_ret
            else:
                local_slots, overlap_stats = overlap_ret, {}
            local_slots = [int(s) for s in local_slots]

            if bool(self.config['mapping'].get('overlap_window_history_within_drift', True)):
                locality_mask = self.pose_distance_threshold(
                    self.config['mapping']['max_drift'], kf_ids_list, reference_pose=current_pose[0]
                )
                history_pool = [i for i, keep in enumerate(locality_mask) if keep]
                if len(history_pool) == 0:
                    history_pool = list(range(len(kf_ids_list)))
            else:
                history_pool = list(range(len(kf_ids_list)))
            exclude_slots = set(int(s) for s in (local_slots + last_recent))
            history_pool = [int(s) for s in history_pool if int(s) not in exclude_slots]

            history_fixed_num = min(
                max(0, int(self.config['mapping'].get('overlap_window_history_fixed_num', 2))),
                history_quota,
            )
            history_fixed_slots = self._sample_uniform_slots(history_pool, history_fixed_num)
            history_random_budget = max(0, history_quota - len(history_fixed_slots))

            global_random_num = min(
                max(0, int(self.config['mapping'].get('overlap_window_history_global_random_num', 0))),
                history_random_budget,
            )
            history_random_quota = max(0, history_random_budget - global_random_num)

            fixed_set = set(int(s) for s in history_fixed_slots)
            history_rand_pool = [int(s) for s in history_pool if int(s) not in fixed_set]
            if len(history_rand_pool) > 0 and history_random_quota > 0:
                if len(history_rand_pool) <= history_random_quota:
                    history_rand_slots = history_rand_pool
                else:
                    perm = np.random.permutation(np.arange(len(history_rand_pool)))[:history_random_quota]
                    history_rand_slots = [int(history_rand_pool[int(i)]) for i in perm]
            else:
                history_rand_slots = []

            if global_random_num > 0:
                used = set(int(s) for s in (last_recent + local_slots + history_fixed_slots + history_rand_slots))
                global_pool = [int(s) for s in range(len(kf_ids_list)) if int(s) not in used]
                if len(global_pool) > 0:
                    if len(global_pool) <= global_random_num:
                        global_rand_slots = global_pool
                    else:
                        perm = np.random.permutation(np.arange(len(global_pool)))[:global_random_num]
                        global_rand_slots = [int(global_pool[int(i)]) for i in perm]
                    history_rand_slots = self._dedup_keep_order(history_rand_slots + global_rand_slots)

            anchor = []
            if bool(self.config['mapping'].get('overlap_window_use_global_anchor', False)):
                anchor_slot = int(self.config['mapping'].get('overlap_window_global_anchor_slot', 0))
                if 0 <= anchor_slot < len(kf_ids_list):
                    anchor = [anchor_slot]

            merged_order = anchor + last_recent + local_slots + history_fixed_slots + history_rand_slots
            merged = self._dedup_keep_order(merged_order)
            if not bool(self.config['mapping'].get('overlap_window_preserve_order', True)):
                merged = sorted(merged)
            optim_kf_indices = [s for s in merged if s not in anchor]
            local_top_slots = [int(s) for s in overlap_stats.get("selected_top", [])]
            local_rand_slots = [int(s) for s in overlap_stats.get("selected_rand", [])]
            if len(overlap_stats) == 0:
                local_rand_slots = local_slots
            window_pack = {
                "recent": last_recent,
                "local_top": local_top_slots,
                "local_rand": local_rand_slots,
                "mid": history_rand_slots,
                "history_fixed": history_fixed_slots,
                "history_rand": history_rand_slots,
                "global": anchor,
                "all": merged,
                "optim": optim_kf_indices,
                "overlap_local": local_slots,
                "overlap_history": history_fixed_slots + history_rand_slots,
                "overlap_recent": last_recent,
                "overlap_stats": overlap_stats,
            }

        if len(optim_kf_indices) > 0:
            optim_seed = poses_fixed[optim_kf_indices]
            if self.config['mapping']['optim_cur']:
                optim_seed = torch.cat([optim_seed, current_pose], dim=0)

            cur_rot, cur_trans, pose_optimizer = self.slam.get_pose_param_optim(optim_seed)
            pose_optim = self.slam.matrix_from_tensor(cur_rot, cur_trans).to(self.device)

            poses_all = poses_fixed.clone()
            poses_all[optim_kf_indices] = pose_optim[:len(optim_kf_indices)]
            if self.config['mapping']['optim_cur']:
                poses_all = torch.cat([poses_all, pose_optim[-1:]], dim=0)
            else:
                poses_all = torch.cat([poses_all, current_pose], dim=0)
        else:
            poses_all = torch.cat([poses_fixed, current_pose], dim=0)

        # Keep ray sampling and pose optimization aligned with the overlap window.
        window_active = len(window_pack["all"]) > 0
        if window_active:
            ba_sample_slots = self._dedup_keep_order([int(i) for i in window_pack["all"]])
        else:
            ba_sample_slots = list(range(len(kf_ids_list)))
        ba_sample_db_slots = [
            int(kf_db_slots[int(i)])
            for i in ba_sample_slots
            if 0 <= int(i) < len(kf_db_slots)
        ]
        if len(ba_sample_db_slots) == 0 and len(kf_db_slots) > 0:
            ba_sample_db_slots = [int(i) for i in kf_db_slots]
            ba_sample_slots = list(range(len(kf_ids_list)))
        optim_kf_frame_ids = [int(kf_ids_list[i]) for i in optim_kf_indices] if len(optim_kf_indices) > 0 else []
        ba_sample_frame_ids = [int(kf_ids_list[i]) for i in ba_sample_slots] if len(kf_ids_list) > 0 else []
        
        # Set up optimizer
        self.map_optimizer.zero_grad()
        if pose_optimizer is not None:
            pose_optimizer.zero_grad()
        
        current_rays = torch.cat([batch['direction'], batch['rgb'], batch['depth'][..., None]], dim=-1)
        current_rays = current_rays.reshape(-1, current_rays.shape[-1])

        current_sample_count = max(
            self.config['mapping']['sample'] // max(1, len(ba_sample_slots)),
            self.config['mapping']['min_pixels_cur'],
        )

        active_iters = int(self.config['mapping']['iters'])

        db_to_local_slot = {int(db_slot): int(local_slot) for local_slot, db_slot in enumerate(kf_db_slots)}

        for i in range(active_iters):
            self._maybe_save_mapping_visualization(batch, cur_frame_id, i, poses_all[-1])

            # Sample rays with real frame ids
            # rays [bs, 7]
            # frame_ids [bs]
            self.global_step += 1

            total_bs = int(self.config['mapping']['sample'])
            pixs_per_image = max(
                total_bs // max(1, len(ba_sample_slots)),
                self.config['mapping']['min_pixels_cur'],
            )
            rays, kf_idx_db, _ = self.keyframe.sample_global_rays(
                total_bs, cur_frame_id, kf_slots=ba_sample_db_slots
            )
            kf_idx = torch.as_tensor(
                [db_to_local_slot.get(int(slot), 0) for slot in kf_idx_db.detach().cpu().tolist()],
                dtype=torch.long,
                device=self.device,
            )
            del kf_idx_db

            current_sample_count = int(pixs_per_image)
            idx_cur = torch.randint(
                0, self.dataset.H * self.dataset.W, (current_sample_count,), device=current_rays.device
            )
            current_rays_batch = current_rays[idx_cur, :]

            rays = torch.cat([rays, current_rays_batch], dim=0) # N, 7  关键帧光线+当前帧光线
            # print("kf_id",ids//self.config['mapping']['keyframe_every'])
            # print("kf_idx",kf_idx)
            
            # ids_all = torch.cat([kf_idx//self.config['mapping']['keyframe_every'], -torch.ones((len(idx_cur)))]).to(torch.int64)
            ids_all = torch.cat([
                kf_idx,                                            # local slot in poses_all
                -torch.ones(len(current_rays_batch), dtype=torch.long,
                            device=kf_idx.device)                  # 当前帧记 -1
            ]).to(torch.int64)

        #     rays = torch.cat([rays, current_rays_batch], dim=0) # N, 7  关键帧光线+当前帧光线
        #     # print("kf_id",ids//self.config['mapping']['keyframe_every'])

        #     # ids_all = torch.cat([ids//self.config['mapping']['keyframe_every'], -torch.ones((len(idx_cur)))]).to(torch.int64)
        #     ids_all = torch.cat([
        #     kf_idx,                                            # ← 直接用槽位号
        #     -torch.ones(len(idx_cur), dtype=torch.long,
        #                 device=kf_idx.device)                  # 当前帧记 -1
        #   ])


            rays_d_cam = rays[..., :3].to(self.device)  # direction
            target_s = rays[..., 3:6].to(self.device)  # rgb
            target_d = rays[..., 6:7].to(self.device)  # depth

            # [N, Bs, 1, 3] * [N, 1, 3, 3] = (N, Bs, 3)
            rays_d = torch.sum(rays_d_cam[..., None, None, :] * poses_all[ids_all, None, :3, :3], -1)
            rays_o = poses_all[ids_all, None, :3, -1].repeat(1, rays_d.shape[1], 1).reshape(-1, 3)
            rays_d = rays_d.reshape(-1, 3)


            ret = self.model.forward(
                rays_o,
                rays_d,
                target_s,
                target_d,
                frame_id=cur_frame_id,
                global_step=self.global_step,
                is_tracking=False,
                skl_iter=i,
                skl_iters=active_iters,
            )
            loss = self.slam.get_loss_from_ret(ret, smooth=True)
            loss.backward(retain_graph=True)
            
            if (i + 1) % self.config["mapping"]["map_accum_step"] == 0:
               
                if (i + 1) > self.config["mapping"]["map_wait_step"]:
                    self.map_optimizer.step()
                else:
                    print('Wait update')
                self.map_optimizer.zero_grad()

            if pose_optimizer is not None and (i + 1) % self.config["mapping"]["pose_accum_step"] == 0:
                pose_optimizer.step()
                # get SE3 poses to do forward pass
                pose_optim = self.slam.matrix_from_tensor(cur_rot, cur_trans)
                pose_optim = pose_optim.to(self.device)

                poses_all = poses_fixed.clone()
                poses_all[optim_kf_indices] = pose_optim[:len(optim_kf_indices)]
                if self.config['mapping']['optim_cur']:
                    poses_all = torch.cat([poses_all, pose_optim[-1:]], dim=0)
                else:
                    current_pose = self.est_c2w_data[cur_frame_id][None, ...]
                    poses_all = torch.cat([poses_all, current_pose], dim=0)

                # zero_grad here
                pose_optimizer.zero_grad()
        
        if pose_optimizer is not None and len(optim_kf_indices) > 0:
            pose_optim_final = self.slam.matrix_from_tensor(cur_rot, cur_trans).detach().clone()

            for local_i, kf_i in enumerate(optim_kf_indices):
                fid = int(frame_ids_all[kf_i].item())
                self.est_c2w_data[fid] = pose_optim_final[local_i]

            if self.config['mapping']['optim_cur']:
                print('Update current pose')
                self.est_c2w_data[cur_frame_id] = pose_optim_final[-1]
                pose_optim = pose_optim_final[-1]
            else:
                pose_optim = self.est_c2w_data[cur_frame_id]

            c2w_est_prev = self.est_c2w_data[cur_frame_id-1]
            
            priority = pose_dist_matrix(pose_optim, c2w_est_prev)
        
        rsdf_loss = ret['rsdf_loss'].cpu().item()
        psnr = ret['psnr'].cpu().item()
        
        return priority.cpu().item(), rsdf_loss, psnr

    def _consume_tracking_loss_ba_requests(self, max_requests=None):
        if self.ba_queue is None:
            return 0

        limit = self.tracking_loss_ba_max_per_cycle if max_requests is None else max_requests
        if limit is None:
            limit = self.tracking_loss_ba_max_per_cycle
        limit = int(limit)
        unlimited = limit <= 0

        handled = 0
        while unlimited or handled < limit:
            try:
                request = self.ba_queue.get_nowait()
            except pyqueue.Empty:
                break

            if isinstance(request, dict):
                frame_id = int(request.get('frame_id'))
                batch = request.get('batch')
                tracking_loss = request.get('tracking_loss', None)
                request_priority = request.get('priority', None)
                request_rsdf_loss = request.get('rsdf_loss', None)
                request_psnr = request.get('psnr', None)
            else:
                frame_id, batch, tracking_loss = request[:3]
                frame_id = int(frame_id)
                request_priority = None
                request_rsdf_loss = None
                request_psnr = None

            if batch is None:
                continue

            keyframe_ready = frame_id in self.keyframe.id2slot
            if not keyframe_ready:
                keyframe_ready = bool(self.keyframe.add_keyframe(
                    batch,
                    priority=request_priority,
                    rsdf_loss=request_rsdf_loss,
                    psnr=request_psnr,
                    force=True,
                    tracking_best_loss=self._tracking_best_loss_for_frame(frame_id),
                ))
                if keyframe_ready:
                    if tracking_loss is None:
                        print(f'[Mapper] added keyframe {frame_id} (tracking_loss_ba)')
                    else:
                        print(
                            f'[Mapper] added keyframe {frame_id} '
                            f'(tracking_loss_ba, L={float(tracking_loss):.6f})'
                        )
            else:
                print(f'[BA][TrackingLoss] keyframe {frame_id} already in KeyFrameDB before BA')

            if not keyframe_ready and frame_id not in self.keyframe.id2slot:
                if tracking_loss is None:
                    print(f'[BA][TrackingLoss] skip frame {frame_id}: keyframe_db_insert_failed')
                else:
                    print(
                        f'[BA][TrackingLoss] skip frame {frame_id}: '
                        f'keyframe_db_insert_failed, L={float(tracking_loss):.6f}'
                    )
                continue

            if tracking_loss is None:
                print(f'[BA][TrackingLoss] start frame {frame_id}')
            else:
                print(f'[BA][TrackingLoss] start frame {frame_id}: L={float(tracking_loss):.6f}')

            priority, rsdf_loss, psnr = self.global_BA(batch, frame_id)
            handled += 1
            if tracking_loss is None:
                print(
                    f'[BA][TrackingLoss] done frame {frame_id}: '
                    f'priority={float(priority):.6f}, rsdf_loss={float(rsdf_loss):.6f}, psnr={float(psnr):.3f}'
                )
            else:
                print(
                    f'[BA][TrackingLoss] done frame {frame_id}: '
                    f'L={float(tracking_loss):.6f}, priority={float(priority):.6f}, '
                    f'rsdf_loss={float(rsdf_loss):.6f}, psnr={float(psnr):.3f}'
                )

        return handled


    
    
    def convert_relative_pose(self, idx):
        poses = {}
        for i in range(len(self.est_c2w_data[:idx])):
            if i % self.config['mapping']['keyframe_every'] == 0:
                poses[i] = self.est_c2w_data[i]
            else:
                kf_id = i // self.config['mapping']['keyframe_every']
                kf_frame_id = kf_id * self.config['mapping']['keyframe_every']
                c2w_key = self.est_c2w_data[kf_frame_id]
                delta = self.est_c2w_data_rel[i] 
                poses[i] = delta @ c2w_key
        
        return poses

    def run(self):
        # Start mapping
        print(f"[DEBUG MAPPER] Starting mapper, dataset length: {len(self.dataset)}")
        final_frame = len(self.dataset) - 1

        # Explicit end-stage state machine flags
        tracking_finished_during_wait = False
        final_catchup_mode = False

        def _prepare_batch(frame_id: int):
            batch_local = self.dataset[frame_id]
            for k, v in batch_local.items():
                if isinstance(v, torch.Tensor):
                    batch_local[k] = v[None, ...]
                else:
                    batch_local[k] = torch.tensor([v])
            return batch_local

        def _consume_or_add_keyframe(batch_local, priority, rsdf_loss, psnr):
            frame_id_value = batch_local['frame_id']
            fid_local = (
                int(frame_id_value.reshape(-1)[0].item())
                if torch.is_tensor(frame_id_value)
                else int(frame_id_value)
            )
            current_keyframe_added = False
            current_keyframe_source = None
            consumed = []
            while True:
                try:
                    queue_item = self.kf_queue.get_nowait()
                except pyqueue.Empty:
                    break
                if len(queue_item) >= 5:
                    batch_queue, prio, rsdf, psnr_kf, kf_meta = queue_item[:5]
                else:
                    batch_queue, prio, rsdf, psnr_kf = queue_item
                    kf_meta = {}
                force_queue_kf = bool(kf_meta.get('force', False)) if isinstance(kf_meta, dict) else bool(kf_meta)
                fid = batch_queue['frame_id']
                fid_int = int(fid.item()) if torch.is_tensor(fid) else int(fid)
                was_new_keyframe = fid_int not in self.keyframe.id2slot
                keyframe_added = self.keyframe.add_keyframe(
                    batch_queue,
                    priority=prio,
                    rsdf_loss=rsdf,
                    psnr=psnr_kf,
                    force=force_queue_kf,
                    tracking_best_loss=self._tracking_best_loss_for_frame(fid_int),
                )
                if keyframe_added and isinstance(kf_meta, dict) and kf_meta.get('source') == 'tracking_loss':
                    tracking_loss = kf_meta.get('tracking_loss', None)
                    status = 'added' if was_new_keyframe else 'updated'
                    if tracking_loss is None:
                        print(f"[Mapper] {status} keyframe {fid_int} (tracking_loss)")
                    else:
                        print(
                            f"[Mapper] {status} keyframe {fid_int} "
                            f"(tracking_loss, L={float(tracking_loss):.6f})"
                        )
                consumed.append(fid_int)
            if consumed:
                print(f"[Mapper] consumed {len(consumed)} tracking-loss keyframe(s): {consumed}")

            current_already_exists = fid_local in self.keyframe.id2slot
            if (
                not current_already_exists
                and len(self.keyframe.frame_ids) > 0
            ):
                ref_frame_id = int(self.keyframe.frame_ids[-1])
                if ref_frame_id < fid_local:
                    overlap_ratio, valid_samples = self._reprojection_overlap_ratio(
                        batch_local,
                        self.est_c2w_data[fid_local],
                        self.est_c2w_data[ref_frame_id],
                    )
                    should_add_reprojection = (
                        overlap_ratio is not None
                        and overlap_ratio < self.reprojection_keyframe_overlap_threshold
                    )
                    if should_add_reprojection:
                        current_keyframe_added = bool(self.keyframe.add_keyframe(
                            batch_local,
                            priority=priority,
                            rsdf_loss=rsdf_loss,
                            psnr=psnr,
                            force=False,
                            tracking_best_loss=self._tracking_best_loss_for_frame(fid_local),
                        ))
                        if current_keyframe_added:
                            current_keyframe_source = 'reprojection_overlap'
                            print(
                                f'[Keyframe][ReprojectionOverlap] add frame {fid_local}: '
                                f'overlap={overlap_ratio:.6f} < '
                                f'{self.reprojection_keyframe_overlap_threshold:.6f}, '
                                f'ref={ref_frame_id}, valid_samples={valid_samples}'
                            )
                    current_already_exists = fid_local in self.keyframe.id2slot

            if (
                not current_already_exists
                and fid_local % self.config['mapping']['keyframe_every'] == 0
            ):
                current_keyframe_added = bool(self.keyframe.add_keyframe(
                    batch_local,
                    priority=priority,
                    rsdf_loss=rsdf_loss,
                    psnr=psnr,
                    tracking_best_loss=self._tracking_best_loss_for_frame(fid_local),
                ))
                current_keyframe_source = 'periodic'

            return current_keyframe_added, current_keyframe_source

        mapping_stride = int(self.config['mapping']['map_every'])
        while True:
            # -------------------- [A] Final catch-up mode --------------------
            # Once tracking is done, mapper only catches up to final_frame.
            if final_catchup_mode:
                while int(self.mapping_idx[0]) < final_frame:
                    current_map_id = int(self.mapping_idx[0]) + mapping_stride
                    if current_map_id > final_frame:
                        current_map_id = final_frame

                    print(f"[DEBUG MAPPER] Final mapping frame: {current_map_id}")
                    batch = _prepare_batch(current_map_id)
                    priority, rsdf_loss, psnr = self.global_BA(batch, current_map_id)
                    self.mapping_idx[0] = current_map_id
                    current_kf_added, current_kf_source = _consume_or_add_keyframe(
                        batch, priority, rsdf_loss, psnr
                    )
                    if current_kf_added:
                        print(f'[Mapper] add keyframe {batch["frame_id"].item()} ({current_kf_source})')
                    self._consume_tracking_loss_ba_requests()
                    self._save_visualization_outputs(current_map_id)

                self._consume_tracking_loss_ba_requests(max_requests=0)
                print(f"[DEBUG MAPPER] Final mapping done, mapping_idx={int(self.mapping_idx[0])}")
                break

            # First frame mapping bootstrap
            if self.tracking_idx[0] == 0 and self.mapping_first_frame[0] == 0:
                batch = self.dataset[0]
                self.first_frame_mapping(batch, self.config['mapping']['first_iters'])
                time.sleep(0.1)
                continue

            # ---------------- [B] Wait for tracking or detect finish ---------
            tracking_finished_during_wait = False
            while self.tracking_idx[0] <= self.mapping_idx[0] + mapping_stride:
                if self.tracking_idx[0] >= final_frame:
                    print(f"[DEBUG MAPPER] Tracking finished during wait, switching to final catch-up")
                    tracking_finished_during_wait = True
                    final_catchup_mode = True
                    break
                # stop_event means tracker finished; do not early-save current mapping_idx
                if self.stop_event is not None and self.stop_event.is_set() and self.tracking_idx[0] >= final_frame:
                    print("[DEBUG MAPPER] stop_event set and tracking finished, switching to final catch-up")
                    tracking_finished_during_wait = True
                    final_catchup_mode = True
                    break
                if self._consume_tracking_loss_ba_requests() > 0:
                    continue
                time.sleep(0.4)

            if tracking_finished_during_wait:
                continue

            # -------------------- Normal mapping step ------------------------
            current_map_id = int(self.mapping_idx[0]) + mapping_stride
            if current_map_id > final_frame:
                current_map_id = final_frame
            batch = _prepare_batch(current_map_id)
            priority, rsdf_loss, psnr = self.global_BA(batch, current_map_id)
            self.mapping_idx[0] = current_map_id
            print("use mapping frame:%d", current_map_id)

            current_kf_added, current_kf_source = _consume_or_add_keyframe(
                batch, priority, rsdf_loss, psnr
            )
            if current_kf_added:
                print(f'[Mapper] add keyframe {batch["frame_id"].item()} ({current_kf_source})')
            self._consume_tracking_loss_ba_requests()
            self._save_visualization_outputs(current_map_id)

            # Regular periodic vis/save only in normal mode (never in final catch-up)
            if int(self.mapping_idx[0]) % int(self.config['mesh'].get('vis', 1)) == 0:
                idx_vis = int(self.mapping_idx[0])
                mesh_out_file = self.slam.save_mesh(
                    idx_vis, voxel_size=self.config['mesh']['voxel_eval']
                )
                self.slam.save_poses(os.path.join(self.config['data']['output'], self.config['data']['exp_name']), idx_vis)
                if mesh_out_file and self.config['mesh'].get('cull_mesh', True):
                    cull_mesh(mesh_out_file, self.config, self.dataset, self.device,
                              estimate_c2w_list=self.est_c2w_data[:idx_vis+1])
                pose_relative = self.convert_relative_pose(idx_vis)
                self.slam.pose_eval_func()(self.slam.pose_gt, self.est_c2w_data[:idx_vis], 1,
                                           os.path.join(self.config['data']['output'], self.config['data']['exp_name']),
                                           idx_vis, psnr=self.slam.tpsnr)
                self.slam.pose_eval_func()(self.slam.pose_gt, pose_relative, 1,
                                           os.path.join(self.config['data']['output'], self.config['data']['exp_name']),
                                           idx_vis, psnr=self.slam.tpsnr, img='pose_r', name='output_relative.txt')

            # Tracking may have finished after this normal step; enter final catch-up next loop.
            if self.tracking_idx[0] >= final_frame:
                final_catchup_mode = True

        # --------------------- [D] Unique final save exit --------------------
        final_idx = int(self.mapping_idx[0])
        if final_idx != final_frame:
            print(f"[WARN MAPPER] final mapping_idx={final_idx}, expected final_frame={final_frame}")
        print(f"[DEBUG MAPPER] Final save_mesh with idx={final_idx}, tracking_idx={self.tracking_idx[0]}, mapping_idx={self.mapping_idx[0]}")
        mesh_out_file = self.slam.save_mesh(
            final_idx, voxel_size=self.config['mesh']['voxel_final']
        )
        self.slam.save_poses(os.path.join(self.config['data']['output'], self.config['data']['exp_name']), final_idx)
        if mesh_out_file and self.config['mesh'].get('cull_mesh', True):
            cull_mesh(mesh_out_file, self.config, self.dataset, self.device,
                      estimate_c2w_list=self.est_c2w_data[:final_idx+1])
        pose_relative = self.convert_relative_pose(final_idx)
        self.slam.pose_eval_func()(self.slam.pose_gt, self.est_c2w_data[:final_idx], 1,
                                   os.path.join(self.config['data']['output'], self.config['data']['exp_name']),
                                   final_idx, psnr=self.slam.tpsnr)
        self.slam.pose_eval_func()(self.slam.pose_gt, pose_relative, 1,
                                   os.path.join(self.config['data']['output'], self.config['data']['exp_name']),
                                   final_idx, psnr=self.slam.tpsnr, img='pose_r', name='output_relative.txt')
        self._save_visualization_outputs(final_idx, force=True)

        
        
        
