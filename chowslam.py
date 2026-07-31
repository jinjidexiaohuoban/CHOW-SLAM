import os
#os.environ['TCNN_CUDA_ARCHITECTURES'] = '86'
# os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Package imports
import torch
import torch.optim as optim
import numpy as np
import random
import torch.nn.functional as F
import argparse
import shutil
import json
import time

from torch.utils.data import DataLoader
from tqdm import tqdm
from pytorch3d.transforms import matrix_to_quaternion

# Local imports
import config
from model.scene_rep import JointEncoding
from model.keyframe import KeyFrameDatabase
from datasets.dataset import get_dataset
from utils import coordinates, extract_mesh,save_image
from tools.eval_ate import pose_evaluation
from optimization.utils import at_to_transform_matrix, qt_to_transform_matrix, matrix_to_axis_angle


# Multiprocessing imports
import torch.multiprocessing as mp
mp.set_sharing_strategy('file_system')
from mp_slam.tracker import Tracker
from mp_slam.mapper import Mapper


class _SlamCtx:
    """
    Picklable context object passed to subprocess entry-points.

    Rules:
    - Only shared-memory tensors, mp primitives (Queue/Event), plain dicts,
      and bound-box tensors are allowed here.
    - No dataset or optimizer instances.
    - All helper methods from CHOWSLAM that Mapper/Tracker call via self.slam.*
      are replicated here so the subprocesses do not need a CHOWSLAM instance.
    """

    def __init__(
        self,
        config,
        model,
        est_c2w_data,
        est_c2w_data_rel,
        tracking_best_loss_data,
        mapping_first_frame,
        mapping_idx,
        tracking_idx,
        keyframeDatabase,
        map_optimizer_state,
        kf_queue,
        ba_queue,
        stop_event,
        bounding_box,
        marching_cube_bound,
        pose_gt,
        psnr_list,
        psnr_per_frame,
        matrix_to_tensor,
        matrix_from_tensor,
    ):
        self.config = config
        self.model = model
        try:
            self.device = next(self.model.parameters()).device
        except (StopIteration, AttributeError):
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.est_c2w_data = est_c2w_data
        self.est_c2w_data_rel = est_c2w_data_rel
        self.tracking_best_loss_data = tracking_best_loss_data
        self.mapping_first_frame = mapping_first_frame
        self.mapping_idx = mapping_idx
        self.tracking_idx = tracking_idx
        self.keyframeDatabase = keyframeDatabase
        self.map_optimizer_state = map_optimizer_state
        self.kf_queue = kf_queue
        self.ba_queue = ba_queue
        self.stop_event = stop_event
        self.bounding_box = bounding_box
        self.marching_cube_bound = marching_cube_bound
        self.pose_gt = pose_gt
        self.psnr_list = psnr_list
        self.psnr_per_frame = psnr_per_frame
        self.matrix_to_tensor = matrix_to_tensor
        self.matrix_from_tensor = matrix_from_tensor
        # These are set by Mapper/Tracker after they build their local dataset
        self.tpsnr = 0.0
        self.psnr = None
        self.psnr_ray = None

    # ------------------------------------------------------------------
    # Helper methods forwarded from CHOWSLAM – used by Mapper/Tracker via
    # self.slam.*
    # ------------------------------------------------------------------

    def pose_eval_func(self):
        return pose_evaluation

    def select_samples(self, H, W, samples):
        total = int(H) * int(W)
        count = int(samples)
        if count <= total:
            return torch.randperm(total)[:count]
        return torch.randint(total, (count,))
    
    def get_loss_from_ret(self, ret, rgb=True, sdf=True, depth=True, fs=True, smooth=False, is_tracking=False):
        loss = 0
        if not self.config['training']['raw']:
            fs_weight_t   = self.config["tracking"]["fs_weight"]
            center_weight_t = self.config["tracking"]["center_weight"]
            tail_weight_t   = self.config["tracking"]["tail_weight"]
            depth_weight_t  = self.config["tracking"]["depth_weight"]
            color_weight_t  = self.config["tracking"]["color_weight"]
            fs_weight_m     = self.config["mapping"]["fs_weight"]
            center_weight_m = self.config["mapping"]["center_weight"]
            tail_weight_m   = self.config["mapping"]["tail_weight"]
            depth_weight_m  = self.config["mapping"]["depth_weight"]
            color_weight_m  = self.config["mapping"]["color_weight"]
            if is_tracking:
                loss = (fs_weight_t * ret["fs_loss"] + center_weight_t * ret["center_loss"] +
                        tail_weight_t * ret["tail_loss"] + depth_weight_t * ret["depth_loss"] +
                        color_weight_t * ret['rgb_loss'])
            else:
                loss = (fs_weight_m * ret["fs_loss"] + center_weight_m * ret["center_loss"] +
                        tail_weight_m * ret["tail_loss"] + depth_weight_m * ret["depth_loss"] +
                        color_weight_m * ret["rgb_loss"])
            # Non-raw mode uses split SDF supervision with the weights above.
            if smooth:
                loss += self.config['training']['smooth_weight'] * self._smoothness(
                    self.config['training']['smooth_pts'],
                    self.config['training']['smooth_vox'],
                    margin=self.config['training']['smooth_margin'],
                )
        else:
            if rgb:
                loss += self.config['training']['rgb_weight'] * ret['rgb_loss']
            if depth:
                loss += self.config['training']['depth_weight'] * ret['depth_loss']
            if sdf:
                loss += self.config['training']['sdf_weight'] * ret["sdf_loss"]
            if fs:
                loss += self.config['training']['fs_weight'] * ret["fs_loss"]
            if smooth:
                loss += self.config['training']['smooth_weight'] * self._smoothness(
                    self.config['training']['smooth_pts'],
                    self.config['training']['smooth_vox'],
                    margin=self.config['training']['smooth_margin'],
                )
        skl_loss = ret.get("skl_loss", None)
        skl_lambda = ret.get("skl_lambda", 0.0)
        # print(f"skl_loss: {skl_loss}, skl_lambda: {skl_lambda}")
        if skl_loss is not None:
            if torch.is_tensor(skl_lambda):
                skl_lambda = float(skl_lambda.detach().item())
            if float(skl_lambda) > 0.0:
                loss += float(skl_lambda) * skl_loss
        self.psnr = ret["psnr_full"]
        self.psnr_ray = ret['psnr']
        self.psnr_list.append(ret["psnr_full"].item())
        frame_id = getattr(self.model, 'current_frame_id', None)
        if frame_id is not None:
            self.psnr_per_frame[frame_id] = ret["psnr_full"].item()
        if len(self.psnr_per_frame) > 0:
            self.tpsnr = sum(self.psnr_per_frame.values()) / len(self.psnr_per_frame)
        else:
            self.tpsnr = sum(self.psnr_list) / len(self.psnr_list) if self.psnr_list else 0.0
        return loss

    def _smoothness(self, sample_points=256, voxel_size=0.1, margin=0.05, color=False):
        volume = self.bounding_box[:, 1] - self.bounding_box[:, 0]
        grid_size = (sample_points - 1) * voxel_size
        offset_max = volume - grid_size - 2 * margin
        offset = torch.rand(3).to(offset_max) * offset_max + margin
        coords = coordinates(sample_points - 1, 'cpu', flatten=False).float().to(volume)
        pts = (coords + torch.rand((1, 1, 1, 3)).to(volume)) * voxel_size + self.bounding_box[:, 0] + offset
        if self.config['grid']['tcnn_encoding']:
            pts = (pts - self.bounding_box[:, 0]) / (self.bounding_box[:, 1] - self.bounding_box[:, 0])
        sdf = self.model.query_sdfsdf(pts, embed=True)
        tv_x = torch.pow(sdf[1:, ...] - sdf[:-1, ...], 2).sum()
        tv_y = torch.pow(sdf[:, 1:, ...] - sdf[:, :-1, ...], 2).sum()
        tv_z = torch.pow(sdf[:, :, 1:, ...] - sdf[:, :, :-1, ...], 2).sum()
        return (tv_x + tv_y + tv_z) / (sample_points ** 3)

    def smoothness(self, *args, **kwargs):
        return self._smoothness(*args, **kwargs)

    def get_pose_param_optim(self, poses, mapping=True):
        task = 'mapping' if mapping else 'tracking'
        if self.config['training']['rot_rep'] == 'axis_angle':
            cur_trans = torch.nn.parameter.Parameter(poses[:, :3, 3])
            cur_rot = torch.nn.parameter.Parameter(self.matrix_to_tensor(poses[:, :3, :3]))
            pose_optimizer = torch.optim.Adam(
                [{"params": cur_rot,   "lr": self.config[task]['lr_rot']},
                 {"params": cur_trans, "lr": self.config[task]['lr_trans']}])
            return cur_rot, cur_trans, pose_optimizer
        elif self.config['training']['rot_rep'] == 'quat':
            cur_trans = torch.nn.parameter.Parameter(poses[:, :3, 3])
            cur_quad = torch.nn.parameter.Parameter(self.matrix_to_tensor(poses[:, :3, :3]))
            pose_optimizer = torch.optim.Adam(
                [{"params": cur_quad,  "lr": self.config[task]['lr_quat']},
                 {"params": cur_trans, "lr": self.config[task]['lr_trans']}])
            return cur_quad, cur_trans, pose_optimizer
        else:
            raise NotImplementedError

    def save_mesh(self, i, voxel_size=0.05, mesh_dir=None):
        """Extract a mesh from the shared neural scene representation."""
        from utils import extract_mesh
        if mesh_dir is None:
            mesh_dir = os.path.join(self.config['data']['output'], self.config['data']['exp_name'], 'mesh')
        os.makedirs(mesh_dir, exist_ok=True)
        mesh_savepath = os.path.join(mesh_dir, '{:05d}_mesh.ply'.format(i))

        if self.config['mesh']['render_color']:
            color_func = self.model.render_surface_color
        else:
            color_func = self.model.query_feature_color
        extract_mesh(
            self.model.query_sdfsdf,
            self.config,
            self.bounding_box,
            color_func=color_func,
            marching_cube_bound=self.marching_cube_bound,
            voxel_size=voxel_size,
            mesh_savepath=mesh_savepath,
        )
        
        if self.config['data'].get('save_image', False):
            self.dataset = getattr(self, 'dataset', None)
            if self.dataset is None:
                self.dataset = getattr(self.model, 'dataset', None)
            if self.dataset is None:
                self.dataset = get_dataset(self.config)
                if hasattr(self.model, "set_dataset"):
                    self.model.set_dataset(self.dataset)
            save_image(
                config=self.config,
                loader=DataLoader(self.dataset, num_workers=0),
                save_path=None,
                name=None,
                write_video=False,
                render_func=self.render_results,
            )
        return mesh_savepath

    def save_poses(self, output_dir, idx):
        import numpy as np
        poses = self.est_c2w_data[:idx + 1].cpu().numpy()
        save_path = os.path.join(output_dir, f'estimate_c2w_{idx}.npy')
        np.save(save_path, poses)
        print(f"Saved {idx+1} poses to {save_path}")
        if self.pose_gt is not None:
            gt_poses = self.pose_gt[:idx + 1].cpu().numpy()
            gt_save_path = os.path.join(output_dir, f'gt_c2w_{idx}.npy')
            np.save(gt_save_path, gt_poses)
            print(f"Saved {idx+1} GT poses to {gt_save_path}")

    def render_results(self,batch,frame_id):
        """
        渲染结果函数 - 与训练时保持完全一致
        不使用边缘裁剪，使用完整图像进行渲染
        """
        c2w_gt = batch['c2w'][0].to(self.device)
        c2w_est = self.est_c2w_data[frame_id]
        
        # 使用完整图像，不进行边缘裁剪（与训练时一致）
        rays_d_cam = batch['direction'].squeeze(0).reshape(-1, 3).to(self.device)  # [N_pixels, 3]
        target_s = batch['rgb'].squeeze(0).reshape(-1, 3).to(self.device)         # [N_pixels, 3]
        target_d = batch['depth'].squeeze(0).reshape(-1, 1).to(self.device)          # [N_pixels, 1]

        # H,W = self.config['cam']['H'],self.config['cam']['W']
        H,W = self.dataset.H,self.dataset.W
        # 不减去边缘，使用完整尺寸

        rays_o = c2w_est[...,:3, -1].expand(rays_d_cam.shape[0], -1).contiguous()  # [N_pixels, 3]
        # rays_d: 相机方向变换到世界坐标系
        rays_d = torch.sum(rays_d_cam[..., None, :] * c2w_est[:3, :3], -1)      # [N_pixels, 3]
        rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)

        # 使用更大的chunk_size以提高渲染质量和一致性
        chunk_size = 1024*8  # 增加chunk_size Replica
        # chunk_size = 1024

        ret_all = {'rgb': [], 'depth': []}
        self.model.eval()
        with torch.no_grad():
            for i in range(0, rays_o.shape[0], chunk_size):
                ro_chunk = rays_o[i:i+chunk_size]
                rd_chunk = rays_d[i:i+chunk_size]
                td_chunk = target_d[i:i+chunk_size]

                # 使用高质量渲染参数，确保与训练时一致
                ret = self.model.render_sdfrays(
                    ro_chunk,
                    rd_chunk,
                    td_chunk,
                    white_bkgd=self.config['training']['white_bkgd'],
                    render=True,
                )
                ret_all['rgb'].append(ret['rgb'])
                ret_all['depth'].append(ret['depth'])

            ret_all['rgb'] = torch.cat(ret_all['rgb'], dim=0)
            ret_all['depth'] = torch.cat(ret_all['depth'], dim=0)
            
            ret_all['rgb'] = ret_all['rgb'].reshape(H, W, 3)
            ret_all['depth'] = ret_all['depth'].reshape(H, W, 1)
        self.model.train()

        return ret_all['rgb'], ret_all['depth']


def _mapping_proc(ctx: _SlamCtx):
    """Mapping subprocess entry-point.

    Constructs the dataset and Mapper inside this process.
    """
    mapper = Mapper(ctx.config, ctx)
    mapper.run()


def _tracking_proc(ctx: _SlamCtx):
    """Tracking subprocess entry-point."""
    while True:
        if ctx.mapping_first_frame[0] == 1:
            print('Start tracking')
            break
        time.sleep(0.5)

    tracker = Tracker(ctx.config, ctx)
    try:
        tracker.run()
    finally:
        ctx.stop_event.set()


class CHOWSLAM():
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dataset = get_dataset(config)
        
        self.create_bounds()
        self.create_pose_data()
        self.get_pose_representation()

        try:
            mp.set_start_method('spawn', force=True)
        except RuntimeError:
            pass
        
        self.create_share_data()

        self.keyframeDatabase = self.create_kf_database(config)
        self.model = JointEncoding(config, self.bounding_box).to(self.device).share_memory()
        self.model.set_dataset(self.dataset)  # 设置dataset并更新相机参数
        
        # 初始化高级损失模块（必须在create_optimizer之前）
        self.psnr_list = []  # 所有迭代的PSNR（保留用于监控）
        self.psnr_per_frame = {}  # 每帧的最新PSNR，key为帧ID
        
        self.create_optimizer()

        
        self.kf_queue = mp.Queue(maxsize=64)
        self.ba_queue = mp.Queue(maxsize=32)

        # 创建停止事件，用于通知映射器结束
        self.stop_event = mp.Event()

        # Tracker and Mapper are constructed inside their respective subprocesses
        # (see _tracking_proc / _mapping_proc).
    
    def create_share_data(self):
        self.create_pose_data()
        self.tracking_best_loss_data = torch.full(
            (self.dataset.num_frames,),
            float('nan'),
            dtype=torch.float32,
        ).share_memory_()
        self.mapping_first_frame = torch.zeros((1)).int().share_memory_()
        self.mapping_idx = torch.zeros((1)).share_memory_()
        self.tracking_idx = torch.zeros((1)).share_memory_()
    
    def seed_everything(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        # torch.backends.cudnn.deterministic = True
        # # torch.use_deterministic_algorithms(True)

        # # 确保CUDA操作的确定性
        # torch.use_deterministic_algorithms(True, warn_only=True)
        
        # # 设置numpy的随机状态
        # np.random.RandomState(seed)
        self.seed = seed
        
    def get_pose_representation(self):
        '''
        Get the pose representation axis-angle or quaternion
        '''
        if self.config['training']['rot_rep'] == 'axis_angle':
            self.matrix_to_tensor = matrix_to_axis_angle
            self.matrix_from_tensor = at_to_transform_matrix
        
        elif self.config['training']['rot_rep'] == "quat":
            print("Using quaternion as rotation representation")
            self.matrix_to_tensor = matrix_to_quaternion
            self.matrix_from_tensor = qt_to_transform_matrix
        else:
            raise NotImplementedError
        
    def create_pose_data(self):
        '''
        Create the pose data
        '''
        num_frames = self.dataset.num_frames
        self.est_c2w_data = torch.zeros((num_frames, 4, 4)).to(self.device).share_memory_()
        self.est_c2w_data_rel = torch.zeros((num_frames, 4, 4)).to(self.device).share_memory_()
        self.load_gt_pose() 
    
    def create_bounds(self):
        '''
        Get the pre-defined bounds for the scene
        '''
        bound_dividable = 0.24
        self.bounding_box = torch.from_numpy(np.array(self.config['mapping']['bound'])).to(torch.float32).to(self.device)
        self.bounding_box[:, 1] = (((self.bounding_box[:, 1] - self.bounding_box[:, 0]) /
                                    bound_dividable).int() + 1) * bound_dividable + self.bounding_box[:, 0]

        self.marching_cube_bound = torch.from_numpy(np.array(self.config['mapping']['marching_cubes_bound'])).to(torch.float32).to(self.device)

    def create_kf_database(self, config):  
        '''
        Create the keyframe database
        '''
        num_kf = int(self.dataset.num_frames // self.config['mapping']['keyframe_every'] + 1)  
        print('#kf:', num_kf)
        print('#Pixels to save:', self.dataset.num_rays_to_save)
        return KeyFrameDatabase(config, 
                                self.dataset.H, 
                                self.dataset.W, 
                                num_kf, 
                                self.dataset.num_rays_to_save, 
                                self.device)
    
    def load_gt_pose(self):
        '''
        Load the ground truth pose
        '''
        self.pose_gt = torch.zeros((self.dataset.num_frames, 4, 4))
        for i, pose in enumerate(self.dataset.poses):
            self.pose_gt[i] = pose
 
    
    






    
    
    


    def create_optimizer(self):
        trainable_parameters = self.model.get_params(self.config['mapping']['lr_decoder'])
        self.map_optimizer = optim.Adam(trainable_parameters, betas=(0.9, 0.99))
    


        
        
        
    
    def run(self):
        # Build a lightweight, picklable context that carries only shared-memory
        # tensors, mp primitives, and the plain config dict.  The heavy dataset
        # and Mapper/Tracker objects are constructed *inside* each subprocess.
        #
        # Subprocesses attach their local dataset to the shared neural map.
        if hasattr(self.model, "dataset"):
            self.model.dataset = None

        ctx = _SlamCtx(
            config=self.config,
            model=self.model,
            est_c2w_data=self.est_c2w_data,
            est_c2w_data_rel=self.est_c2w_data_rel,
            tracking_best_loss_data=self.tracking_best_loss_data,
            mapping_first_frame=self.mapping_first_frame,
            mapping_idx=self.mapping_idx,
            tracking_idx=self.tracking_idx,
            keyframeDatabase=self.keyframeDatabase,
            map_optimizer_state=self.map_optimizer.state_dict(),
            kf_queue=self.kf_queue,
            ba_queue=self.ba_queue,
            stop_event=self.stop_event,
            bounding_box=self.bounding_box,
            marching_cube_bound=self.marching_cube_bound,
            pose_gt=self.pose_gt,
            psnr_list=self.psnr_list,
            psnr_per_frame=self.psnr_per_frame,
            matrix_to_tensor=self.matrix_to_tensor,
            matrix_from_tensor=self.matrix_from_tensor,
        )

        processes = []
        p_mapping = mp.Process(target=_mapping_proc, args=(ctx,))
        p_tracking = mp.Process(target=_tracking_proc, args=(ctx,))
        time.sleep(2)
        p_mapping.start()
        p_tracking.start()
        processes = [p_mapping, p_tracking]

        for p in processes:
            p.join()

        failed_processes = [
            f'{p.name}(exitcode={p.exitcode})'
            for p in processes
            if p.exitcode not in (0, None)
        ]
        if failed_processes:
            raise RuntimeError(
                'SLAM subprocess failed: ' + ', '.join(failed_processes)
            )


        


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run CHOW-SLAM.')
    parser.add_argument('--config', type=str, required=True, help='Path to config file.')
    parser.add_argument('--input_folder', type=str,
                        help='Optional dataset directory that overrides data.datadir.')
    parser.add_argument('--output', type=str,
                        help='Optional output directory that overrides data.output.')
    
    args = parser.parse_args()
    print('Start running...')

    cfg = config.load_config(args.config)
    if args.input_folder is not None:
        cfg['data']['datadir'] = args.input_folder
    if args.output is not None:
        cfg['data']['output'] = args.output

    print("Saving config and script...")
    save_path = os.path.join(cfg["data"]["output"], cfg['data']['exp_name'])
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    shutil.copy(__file__, os.path.join(save_path, os.path.basename(__file__)))

    with open(os.path.join(save_path, 'config.json'),"w", encoding='utf-8') as f:
        f.write(json.dumps(cfg, indent=4))

    slam = CHOWSLAM(cfg)

    slam.run()
