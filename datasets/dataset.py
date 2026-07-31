import glob
import os
import cv2
import torch
import torch.nn.functional as F
import numpy as np
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset
from .utils import get_camera_rays, alphanum_key, as_intrinsics_matrix

def get_dataset(config):
    '''
    Get the dataset class from the config file.
    '''
    if config['dataset'] == 'replica':
        dataset = ReplicaDataset
    
    elif config['dataset'] == 'scannet':
        dataset = ScannetDataset
    
    elif config['dataset'] == 'synthetic':
        dataset = RGBDataset

    elif config['dataset'] == 'apartment':
        dataset = AzureDataset
    
    elif config['dataset'] == 'tum':
        dataset = TUMDataset
    
    elif config['dataset'] == 'azure':
        dataset = AzureDataset
    
    elif config['dataset'] == 'iphone':
        dataset = iPhoneDataset
    
    elif config['dataset'] == 'realsense':
        dataset = RealsenseDataset

    
    return dataset(config, 
                   config['data']['datadir'], 
                   trainskip=config['data']['trainskip'], 
                   downsample_factor=config['data']['downsample'], 
                   sc_factor=config['data']['sc_factor'])

class BaseDataset(Dataset):
    def __init__(self, cfg):
        self.cfg = cfg
        self.max_frames = cfg.get('data', {}).get(
            'max_frames',
            cfg.get('data', {}).get('num_frames', None)
        )
        self.png_depth_scale = cfg['cam']['png_depth_scale']
        downsample = cfg['data']['downsample']
        self.H, self.W = int(cfg['cam']['H'] // downsample),\
            int(cfg['cam']['W'] // downsample)

        self.fx, self.fy =  float(cfg['cam']['fx']) / downsample,\
             float(cfg['cam']['fy']) / downsample
        self.cx, self.cy = float(cfg['cam']['cx']) / downsample,\
             float(cfg['cam']['cy']) / downsample
        self.distortion = np.array(
            cfg['cam']['distortion']) if 'distortion' in cfg['cam'] else None
        self.crop_size = cfg['cam']['crop_edge'] if 'crop_edge' in cfg['cam'] else 0
        self.ignore_w = cfg['tracking']['ignore_edge_W']
        self.ignore_h = cfg['tracking']['ignore_edge_H']

        self.total_pixels = (self.H - self.crop_size*2) * (self.W - self.crop_size*2)
        self.num_rays_to_save = int(self.total_pixels * cfg['mapping']['n_pixels'])

    def _max_frame_count(self):
        if self.max_frames is None:
            return None
        try:
            value = int(self.max_frames)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    def _truncate_to_max_frames(self, attrs, label=None):
        max_frames = self._max_frame_count()
        if max_frames is None:
            return
        lengths = []
        for attr in attrs:
            if hasattr(self, attr):
                try:
                    lengths.append(len(getattr(self, attr)))
                except TypeError:
                    pass
        if hasattr(self, 'frame_ids'):
            try:
                lengths.append(len(self.frame_ids))
            except TypeError:
                pass
        if not lengths:
            return
        limit = min(max_frames, min(lengths))
        for attr in attrs:
            if not hasattr(self, attr):
                continue
            value = getattr(self, attr)
            if isinstance(value, range):
                setattr(self, attr, range(value.start, value.start + limit))
            else:
                setattr(self, attr, value[:limit])
        if hasattr(self, 'frame_ids'):
            if isinstance(self.frame_ids, range):
                self.frame_ids = range(0, limit)
            else:
                self.frame_ids = self.frame_ids[:limit]
        self.num_frames = limit
        print(
            f"[Dataset] max_frames={max_frames}; using {limit} frames"
            + (f" for {label}" if label else "")
        )

    def __len__(self):
        raise NotImplementedError()
    
    def __getitem__(self, index):
        raise NotImplementedError()

class iPhoneDataset(BaseDataset):
    def __init__(self, cfg, basedir, trainskip=1, 
                 downsample_factor=1, translation=0.0, 
                 sc_factor=1., crop=0):
        super(iPhoneDataset, self).__init__(cfg)

        self.basedir = basedir
        self.trainskip = trainskip
        self.downsample_factor = downsample_factor
        self.translation = translation
        self.sc_factor = sc_factor
        self.crop = crop

        self.video_path = os.path.join(self.basedir, 'rgb.mp4')
        if not os.path.exists(os.path.join(basedir, 'images')):
            os.makedirs(os.path.join(basedir, 'images'))
            self.process_video()
        
        self.img_files = [os.path.join(self.basedir, 'images', f) for f in sorted(os.listdir(os.path.join(self.basedir, 'images')), key=alphanum_key) if f.endswith('png')]
        self.depth_paths = [os.path.join(self.basedir, 'depth', f) for f in sorted(os.listdir(os.path.join(basedir, 'depth')), key=alphanum_key) if f.endswith('png')]

        self.poses = self.load_poses(basedir)
        

        self.rays_d = None
        self.tracking_mask = None
        self.frame_ids = range(0, len(self.img_files))
        self.num_frames = len(self.frame_ids)
    
    def __len__(self):
        return self.num_frames
    
    def __getitem__(self, index):
        color_path = self.img_files[index]
        depth_path = self.depth_paths[index]

        color_data = cv2.imread(color_path)
        if '.png' in depth_path:
            depth_data = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        elif '.exr' in depth_path:
            raise NotImplementedError()
        if self.distortion is not None:
            raise NotImplementedError()

        color_data = cv2.cvtColor(color_data, cv2.COLOR_BGR2RGB)
        color_data = color_data / 255.
        depth_data = depth_data.astype(np.float32) / self.png_depth_scale * self.sc_factor

        H, W = depth_data.shape
        color_data = cv2.resize(color_data, (W, H))

        if self.downsample_factor > 1:
            H = H // self.downsample_factor
            W = W // self.downsample_factor
            color_data = cv2.resize(color_data, (W, H), interpolation=cv2.INTER_AREA)
            depth_data = cv2.resize(depth_data, (W, H), interpolation=cv2.INTER_NEAREST)

        if self.rays_d is None:
            self.rays_d = get_camera_rays(self.H, self.W, self.fx, self.fy, self.cx, self.cy)
        
        color_data = torch.from_numpy(color_data.astype(np.float32))
        depth_data = torch.from_numpy(depth_data.astype(np.float32))

        ret = {
            "frame_id": self.frame_ids[index],
            "c2w":  self.poses[index],
            "rgb": color_data,
            "depth": depth_data,
            "direction": self.rays_d,
        }

        return ret
    
    def qTomatrix(self, pose):
        '''
        quaternion to matrix
        '''
        T_WC = np.eye(4)
        T_WC[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
        T_WC[:3, 3] = pose[:3]

        T_WC[:3, 1] *= -1
        T_WC[:3, 2] *= -1
        T_WC = torch.from_numpy(T_WC).float()

        return T_WC

    def load_poses(self, basedir):
        '''
        Load poses from odometry.csv
        '''
        path_to_pose = os.path.join(basedir, 'odometry.csv')
        pose_data = np.loadtxt(path_to_pose, delimiter=',', skiprows=1)
        poses = [self.qTomatrix(pose_data[i][2:]) for i in range(pose_data.shape[0])]

        return poses
    
    def process_video(self):
        '''
        Extract frames from video
        '''
        print('processing video')
        vidcap = cv2.VideoCapture(self.video_path)
        frame_count = 0
        num_frames = vidcap.get(cv2.CAP_PROP_FRAME_COUNT) - 1
        print('num_frames:', num_frames)
        while(frame_count < num_frames):
            success,image = vidcap.read()
            cv2.imwrite(os.path.join(self.basedir, 'images', "{:06d}.png".format(frame_count)), image)     # save frame as JPEG file      
            frame_count += 1
        
        print('processing video... done!')


class ReplicaDataset(BaseDataset):
    def __init__(self, cfg, basedir, trainskip=1, 
                 downsample_factor=1, translation=0.0, 
                 sc_factor=1., crop=0):
        super(ReplicaDataset, self).__init__(cfg)
        self.config = cfg
        self.basedir = basedir
        self.trainskip = trainskip
        self.downsample_factor = downsample_factor
        self.translation = translation
        self.sc_factor = sc_factor
        self.crop = crop
        self.img_files = sorted(glob.glob(f'{self.basedir}/results/frame*.jpg'))
        self.depth_paths = sorted(
            glob.glob(f'{self.basedir}/results/depth*.png'))
        self.load_poses(os.path.join(self.basedir, 'traj.txt'))
        
        fps = 30.0
        t0  = 0.0                    # 起始时间（秒），需要的话自行设置
        img_times = [t0 + i/fps for i in range(len(self.img_files))]   # 秒
        self.timestamp = img_times

        self.rays_d = None
        self.tracking_mask = None
        self.frame_ids = range(0, len(self.img_files))
        self.num_frames = len(self.frame_ids)
        self._truncate_to_max_frames(
            ['img_files', 'depth_paths', 'poses', 'poses_raw', 'timestamp'],
            label='ReplicaDataset',
        )

    def __len__(self):
        return self.num_frames

    
    def __getitem__(self, index):
        color_path = self.img_files[index]
        depth_path = self.depth_paths[index]

        color_data = cv2.imread(color_path)
        if '.png' in depth_path:
            depth_data = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        elif '.exr' in depth_path:
            raise NotImplementedError()
        if self.distortion is not None:
            raise NotImplementedError()

        depth_data = depth_data.astype(np.float32) / self.png_depth_scale * self.sc_factor

        H, W = depth_data.shape
        color_data = cv2.resize(color_data, (W, H), interpolation=cv2.INTER_AREA)

        if self.downsample_factor > 1:
            H = H // self.downsample_factor
            W = W // self.downsample_factor
            color_data = cv2.resize(color_data, (W, H), interpolation=cv2.INTER_AREA)
            depth_data = cv2.resize(depth_data, (W, H), interpolation=cv2.INTER_NEAREST)

        color_data = cv2.cvtColor(color_data, cv2.COLOR_BGR2RGB)
        color_data = color_data / 255.

        if self.rays_d is None:
            self.rays_d = get_camera_rays(self.H, self.W, self.fx, self.fy, self.cx, self.cy)

        color_data = torch.from_numpy(color_data.astype(np.float32))
        depth_data = torch.from_numpy(depth_data.astype(np.float32))

        ret = {
            "frame_id": self.frame_ids[index],
            "c2w": self.poses[index],
            "rgb": color_data,
            "depth": depth_data,
            "direction": self.rays_d,
        }


        return ret


    def load_poses(self, path):
        self.poses = []
        self.poses_raw = []
        with open(path, "r") as f:
            lines = f.readlines()
        for i in range(len(self.img_files)):
            line = lines[i]
            c2w = np.array(list(map(float, line.split()))).reshape(4, 4)
            
            self.poses_raw.append(c2w.copy())
            c2w[:3, 1] *= -1
            c2w[:3, 2] *= -1
            c2w[:3, 3] *= self.sc_factor
            c2w = torch.from_numpy(c2w).float()
           
            self.poses.append(c2w)


class ScannetDataset(BaseDataset):
    def __init__(self, cfg, basedir, trainskip=1, 
                 downsample_factor=1, translation=0.0, 
                 sc_factor=1., crop=0):
        super(ScannetDataset, self).__init__(cfg)

        self.config = cfg
        self.basedir = basedir
        self.trainskip = trainskip
        self.downsample_factor = downsample_factor
        self.translation = translation
        self.sc_factor = sc_factor
        self.crop = crop
        self.img_files_raw = sorted(glob.glob(os.path.join(
            self.basedir, 'color', '*.jpg')), key=lambda x: int(os.path.basename(x)[:-4]))
        self.depth_paths_raw = sorted(
            glob.glob(os.path.join(
            self.basedir, 'depth', '*.png')), key=lambda x: int(os.path.basename(x)[:-4]))
        self.load_poses(os.path.join(self.basedir, 'pose'))
        self.skip_invalid_poses = bool(cfg.get('data', {}).get('skip_invalid_poses', True))
        self._select_frame_lists()

        self.rays_d = None

        if self.config['cam']['crop_edge'] > 0:
            self.H -= self.config['cam']['crop_edge']*2
            self.W -= self.config['cam']['crop_edge']*2
            self.cx -= self.config['cam']['crop_edge']
            self.cy -= self.config['cam']['crop_edge']

    @staticmethod
    def _numeric_file_id(path):
        return int(os.path.splitext(os.path.basename(path))[0])

    def _select_frame_lists(self):
        image_by_id = {self._numeric_file_id(path): path for path in self.img_files_raw}
        depth_by_id = {self._numeric_file_id(path): path for path in self.depth_paths_raw}
        pose_ids = set(self._poses_raw_by_id.keys())
        common_ids = sorted(set(image_by_id.keys()) & set(depth_by_id.keys()) & pose_ids)

        invalid_pose_ids = set(getattr(self, 'invalid_pose_ids', []))
        if self.skip_invalid_poses:
            selected_ids = [fid for fid in common_ids if fid not in invalid_pose_ids]
        else:
            selected_ids = common_ids

        if self.trainskip > 1:
            selected_ids = selected_ids[::self.trainskip]

        self.raw_frame_ids = selected_ids
        self.img_files = [image_by_id[fid] for fid in selected_ids]
        self.depth_paths = [depth_by_id[fid] for fid in selected_ids]
        self.poses_raw = [self._poses_raw_by_id[fid].copy() for fid in selected_ids]
        self.poses = [self._poses_by_id[fid].clone() for fid in selected_ids]

        self.frame_ids = range(0, len(selected_ids))
        self.num_frames = len(self.frame_ids)
        self.timestamp = [fid / 30.0 for fid in selected_ids]
        self._truncate_to_max_frames(
            ['raw_frame_ids', 'img_files', 'depth_paths', 'poses_raw', 'poses', 'timestamp'],
            label='ScannetDataset',
        )

        dropped_invalid = len([fid for fid in common_ids if fid in invalid_pose_ids])
        rgbd_ids = set(image_by_id.keys()) & set(depth_by_id.keys())
        missing_pose = len(rgbd_ids - pose_ids)
        missing_rgbd = len(pose_ids - rgbd_ids)
        if self.skip_invalid_poses and dropped_invalid > 0:
            print(
                f"[ScanNetDataset] skip {dropped_invalid} invalid-pose frames "
                f"from {self.basedir}; raw_frames={len(common_ids)}, valid_frames={self.num_frames}"
            )
        if missing_pose > 0 or missing_rgbd > 0:
            print(
                f"[ScanNetDataset] unmatched files in {self.basedir}: "
                f"missing_pose_for_rgbd={missing_pose}, missing_rgbd_for_pose={missing_rgbd}"
            )
   
    def __len__(self):
        return self.num_frames
  
    def __getitem__(self, index):
        color_path = self.img_files[index]
        depth_path = self.depth_paths[index]

        color_data = cv2.imread(color_path)
        if '.png' in depth_path:
            depth_data = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        elif '.exr' in depth_path:
            raise NotImplementedError()
        if self.distortion is not None:
            raise NotImplementedError()

        color_data = cv2.cvtColor(color_data, cv2.COLOR_BGR2RGB)
        color_data = color_data / 255.
        depth_data = depth_data.astype(np.float32) / self.png_depth_scale * self.sc_factor

        H, W = depth_data.shape
        color_data = cv2.resize(color_data, (W, H))

        if self.downsample_factor > 1:
            H = H // self.downsample_factor
            W = W // self.downsample_factor
            self.fx = self.fx // self.downsample_factor
            self.fy = self.fy // self.downsample_factor
            color_data = cv2.resize(color_data, (W, H), interpolation=cv2.INTER_AREA)
            depth_data = cv2.resize(depth_data, (W, H), interpolation=cv2.INTER_NEAREST)
        
        edge = self.config['cam']['crop_edge']
        if edge > 0:
            # crop image edge, there are invalid value on the edge of the color image
            color_data = color_data[edge:-edge, edge:-edge]
            depth_data = depth_data[edge:-edge, edge:-edge]

        if self.rays_d is None:
            self.rays_d = get_camera_rays(self.H, self.W, self.fx, self.fy, self.cx, self.cy)

        color_data = torch.from_numpy(color_data.astype(np.float32))
        depth_data = torch.from_numpy(depth_data.astype(np.float32))

        ret = {
            "frame_id": self.frame_ids[index],
            "raw_frame_id": self.raw_frame_ids[index],
            "c2w": self.poses[index],
            "rgb": color_data,
            "depth": depth_data,
            "direction": self.rays_d,
        }

        return ret

    def load_poses(self, path):
        self.poses = []
        self.poses_raw = []
        self._poses_by_id = {}
        self._poses_raw_by_id = {}
        self.invalid_pose_ids = []
        pose_paths = sorted(glob.glob(os.path.join(path, '*.txt')),
                            key=lambda x: int(os.path.basename(x)[:-4]))
        for pose_path in pose_paths:
            raw_id = self._numeric_file_id(pose_path)
            try:
                with open(pose_path, "r") as f:
                    lines = f.readlines()
                ls = []
                for line in lines:
                    l = list(map(float, line.split()))
                    ls.append(l)
                c2w_raw = np.array(ls, dtype=np.float32).reshape(4, 4)
            except Exception:
                c2w_raw = np.full((4, 4), np.nan, dtype=np.float32)

            self._poses_raw_by_id[raw_id] = c2w_raw.copy()
            if not np.isfinite(c2w_raw).all():
                self.invalid_pose_ids.append(raw_id)

            c2w = c2w_raw.copy()
            c2w[:3, 1] *= -1
            c2w[:3, 2] *= -1
            c2w[:3, 3] *= self.sc_factor
            self._poses_by_id[raw_id] = torch.from_numpy(c2w).float()


class AzureDataset(BaseDataset):
    def __init__(self, cfg, basedir, trainskip=1, 
                 downsample_factor=1, translation=0.0, 
                 sc_factor=1., crop=0):
        super(AzureDataset, self).__init__(cfg)

        self.config = cfg
        self.basedir = basedir
        self.trainskip = trainskip
        self.downsample_factor = downsample_factor
        self.translation = translation
        self.sc_factor = sc_factor
        self.crop = crop
        self.img_files = sorted(
            glob.glob(os.path.join(self.basedir, 'color', '*.jpg')))
        self.depth_paths = sorted(
            glob.glob(os.path.join(self.basedir, 'depth', '*.png')))      

        self.rays_d = None
        self.frame_ids = range(0, len(self.img_files))
        self.num_frames = len(self.frame_ids)
        self.load_poses(os.path.join(self.basedir, 'pose'))  
        self._apply_max_frames(['img_files', 'depth_paths', 'poses'], 'AzureDataset')
        self.frame_ids = range(0, len(self.img_files))
        self.num_frames = len(self.frame_ids)

        if self.config['cam']['crop_edge'] > 0:
            self.H -= self.config['cam']['crop_edge']*2
            self.W -= self.config['cam']['crop_edge']*2
            self.cx -= self.config['cam']['crop_edge']
            self.cy -= self.config['cam']['crop_edge']
 
    def __len__(self):
        return self.num_frames
 
    def __getitem__(self, index):
        color_path = self.img_files[index]
        depth_path = self.depth_paths[index]

        color_data = cv2.imread(color_path)
        if '.png' in depth_path:
            depth_data = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        elif '.exr' in depth_path:
            raise NotImplementedError()
        if self.distortion is not None:
            raise NotImplementedError()

        color_data = cv2.cvtColor(color_data, cv2.COLOR_BGR2RGB)
        color_data = color_data / 255.
        depth_data = depth_data.astype(np.float32) / self.png_depth_scale * self.sc_factor

        H, W = depth_data.shape
        color_data = cv2.resize(color_data, (W, H))

        if self.downsample_factor > 1:
            H = H // self.downsample_factor
            W = W // self.downsample_factor
            self.fx = self.fx // self.downsample_factor
            self.fy = self.fy // self.downsample_factor
            color_data = cv2.resize(color_data, (W, H), interpolation=cv2.INTER_AREA)
            depth_data = cv2.resize(depth_data, (W, H), interpolation=cv2.INTER_NEAREST)

        edge = self.config['cam']['crop_edge']
        if edge > 0:
            # crop image edge, there are invalid value on the edge of the color image
            color_data = color_data[edge:-edge, edge:-edge]
            depth_data = depth_data[edge:-edge, edge:-edge]

        if self.rays_d is None:
            self.rays_d = get_camera_rays(self.H, self.W, self.fx, self.fy, self.cx, self.cy)

        color_data = torch.from_numpy(color_data.astype(np.float32))
        depth_data = torch.from_numpy(depth_data.astype(np.float32))

        ret = {
            "frame_id": self.frame_ids[index],
            "c2w":  self.poses[index],
            "rgb": color_data,
            "depth": depth_data,
            "direction": self.rays_d
        }

        return ret

    def load_poses(self, path):
        principal_inertia_transform = np.array([[-0.14031718, -0.875229  , -0.46290958,  0.75258389],
                                                    [ 0.217254  , -0.48335774,  0.84803655,  0.32966271],
                                                    [-0.96597712,  0.01842514,  0.2579704 ,  3.28585226],
                                                    [ 0.        ,  0.        ,  0.        ,  1.        ]])
        principal_inertia_transform[:3, 1] *= -1
        principal_inertia_transform[:3, 2] *= -1
        self.poses = []
        if os.path.exists(path):
            with open(path) as f:
                content = f.readlines()

                # Load .log file.
                for i in range(0, len(content), 5):
                    # format %d (src) %d (tgt) %f (fitness)
                    data = list(map(float, content[i].strip().split(' ')))
                    ids = (int(data[0]), int(data[1]))
                    fitness = data[2]

                    # format %f x 16
                    c2w = np.array(
                        list(map(float, (''.join(
                            content[i + 1:i + 5])).strip().split()))).reshape((4, 4))

                    c2w[:3, 1] *= -1
                    c2w[:3, 2] *= -1
                    c2w = torch.from_numpy(c2w).float()
                    self.poses.append(c2w)
        else:
            for i in range(self.num_frames):
                c2w = principal_inertia_transform
                c2w = torch.from_numpy(c2w).float() + 1e-5
                self.poses.append(c2w)


class RGBDataset(BaseDataset):
    def __init__(self, cfg, basedir, trainskip=1, 
                 downsample_factor=1, translation=0.0, 
                 sc_factor=1., crop=0):
        super(RGBDataset, self).__init__(cfg)

        self.basedir = basedir
        self.trainskip = trainskip
        self.downsample_factor = downsample_factor
        self.translation = translation
        self.sc_factor = sc_factor
        self.crop = crop
        self.img_files = [os.path.join(self.basedir, 'images', f) for f in sorted(os.listdir(os.path.join(self.basedir, 'images')), key=alphanum_key) if f.endswith('png')]
        self.depth_paths = [os.path.join(self.basedir, 'depth_filtered', f) for f in sorted(os.listdir(os.path.join(self.basedir, 'depth_filtered')), key=alphanum_key) if f.endswith('png')]
        self.gt_depth_paths = [os.path.join(self.basedir, 'depth', f) for f in sorted(os.listdir(os.path.join(basedir, 'depth')), key=alphanum_key) if f.endswith('png')]


        self.all_poses, valid_poses = self.load_poses(os.path.join(self.basedir, 'trainval_poses.txt'))
        self.all_gt_poses, valid_gt_poses = self.load_poses(os.path.join(basedir, 'poses.txt'))

        init_pose = np.array(self.all_poses[0]).astype(np.float32)
        init_gt_pose = np.array(self.all_gt_poses[0]).astype(np.float32)
        self.align_matrix = init_gt_pose @ np.linalg.inv(init_pose)

        self.poses = []
        for pose in self.all_gt_poses:
            self.poses.append(torch.from_numpy(np.array(pose)).float())
        

        self.rays_d = None
        self.frame_ids = self.get_frame_ids()
        self.num_frames = len(self.frame_ids)
    
    def get_frame_ids(self):
        frame_ids = []
        num_frames = len(self.img_files)
        train_frame_ids = list(range(0, num_frames, self.trainskip))

        self.frame_ids = []
        for id in train_frame_ids:
            #if valid_poses[id]:
            frame_ids.append(id)

        limit = self._max_frame_count(len(frame_ids))
        if limit < len(frame_ids):
            frame_ids = frame_ids[:limit]
            print(f"[Dataset] max_frames={limit}; using {limit} frames for RGBDataset")
        
        return frame_ids
    
    def __len__(self):
        return self.num_frames

    def __getitem__(self, index):
        index = self.frame_ids[index]
        color_path = self.img_files[index]
        depth_path = self.depth_paths[index]

        color_data = cv2.imread(color_path)
        if '.png' in depth_path:
            depth_data = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        elif '.exr' in depth_path:
            raise NotImplementedError()
        if self.distortion is not None:
            raise NotImplementedError()

        color_data = cv2.cvtColor(color_data, cv2.COLOR_BGR2RGB)
        color_data = color_data / 255.
        depth_data = depth_data.astype(np.float32) / self.png_depth_scale * self.sc_factor

        H, W = depth_data.shape
        color_data = cv2.resize(color_data, (W, H))

        if self.downsample_factor > 1:
            H = H // self.downsample_factor
            W = W // self.downsample_factor
            self.fx = self.fx // self.downsample_factor
            self.fy = self.fy // self.downsample_factor
            color_data = cv2.resize(color_data, (W, H), interpolation=cv2.INTER_AREA)
            depth_data = cv2.resize(depth_data, (W, H), interpolation=cv2.INTER_NEAREST)

        if self.rays_d is None:
            self.rays_d = get_camera_rays(H, W, self.fx, self.fy, self.cx, self.cy)

        color_data = torch.from_numpy(color_data.astype(np.float32))
        depth_data = torch.from_numpy(depth_data.astype(np.float32))

        ret = {
            "frame_id": index,
            "c2w":  self.poses[index],
            "rgb": color_data,
            "depth": depth_data,
            "direction": self.rays_d
        }

        return ret

    def load_poses(self, path):
        file = open(path, "r")
        lines = file.readlines()
        file.close()
        poses = []
        valid = []
        lines_per_matrix = 4
        for i in range(0, len(lines), lines_per_matrix):
            if 'nan' in lines[i]:
                valid.append(False)
                poses.append(np.eye(4, 4, dtype=np.float32).tolist())
            else:
                valid.append(True)
                pose_floats = [[float(x) for x in line.split()] for line in lines[i:i+lines_per_matrix]]
                poses.append(pose_floats)

        return poses, valid



class TUMDataset(BaseDataset):
    def __init__(self, cfg, basedir, align=True, trainskip=1, 
                 downsample_factor=1, translation=0.0, 
                 sc_factor=1., crop=0, load=True):
        super(TUMDataset, self).__init__(cfg)

        self.config = cfg
        self.basedir = basedir
        self.trainskip = trainskip
        self.downsample_factor = downsample_factor
        self.translation = translation
        self.sc_factor = sc_factor
        self.crop = crop
        self.timestamp = []

        self.color_paths, self.depth_paths, self.poses = self.loadtum(
            basedir, frame_rate=32)
        print("self.color_paths:",self.color_paths[0])
        print("self.depth_paths:",self.depth_paths[0])
        print("self.poses:",self.poses[0])
        self.frame_ids = range(0, len(self.color_paths))
        self.num_frames = len(self.frame_ids)
        self._truncate_to_max_frames(
            ['color_paths', 'depth_paths', 'poses', 'timestamp', 'rgb_depth_timestamps'],
            label='TUMDataset',
        )

        self.crop_size = cfg['cam']['crop_size'] if 'crop_size' in cfg['cam'] else None

        self.rays_d = None
        sx = self.crop_size[1] / self.W
        sy = self.crop_size[0] / self.H
        self.fx = sx*self.fx
        self.fy = sy*self.fy
        self.cx = sx*self.cx
        self.cy = sy*self.cy
        self.W = self.crop_size[1]
        self.H = self.crop_size[0]

        if self.config['cam']['crop_edge'] > 0:
            self.H -= self.config['cam']['crop_edge']*2
            self.W -= self.config['cam']['crop_edge']*2
            self.cx -= self.config['cam']['crop_edge']
            self.cy -= self.config['cam']['crop_edge']

    def pose_matrix_from_quaternion(self, pvec):
        """ convert 4x4 pose matrix to (t, q) """
        from scipy.spatial.transform import Rotation

        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(pvec[3:]).as_matrix()
        pose[:3, 3] = pvec[:3]
        return pose
    
    def associate_frames(self, tstamp_image, tstamp_depth, tstamp_pose, max_dt=0.08):
        """ pair images, depths, and poses """
        associations = []
        for i, t in enumerate(tstamp_image):
            if tstamp_pose is None:
                j = np.argmin(np.abs(tstamp_depth - t))
                if (np.abs(tstamp_depth[j] - t) < max_dt):
                    associations.append((i, j))

            else:
                j = np.argmin(np.abs(tstamp_depth - t))
                k = np.argmin(np.abs(tstamp_pose - t))

                if (np.abs(tstamp_depth[j] - t) < max_dt) and \
                        (np.abs(tstamp_pose[k] - t) < max_dt):
                    associations.append((i, j, k))

        return associations
    
    def parse_list(self, filepath, skiprows=0):
        """ read list data """
        data = np.loadtxt(filepath, delimiter=' ',
                          dtype=np.unicode_, skiprows=skiprows)
        return data

    def loadtum(self, datapath, frame_rate=-1):
        """ read video data in tum-rgbd format """
        if os.path.isfile(os.path.join(datapath, 'groundtruth.txt')):
            pose_list = os.path.join(datapath, 'groundtruth.txt')
        elif os.path.isfile(os.path.join(datapath, 'pose.txt')):
            pose_list = os.path.join(datapath, 'pose.txt')

        image_list = os.path.join(datapath, 'rgb.txt')
        depth_list = os.path.join(datapath, 'depth.txt')

        image_data = self.parse_list(image_list)
        depth_data = self.parse_list(depth_list)
        pose_data = self.parse_list(pose_list, skiprows=1)
        pose_vecs = pose_data[:, 1:].astype(np.float64)
        
        # 创建新变量存储RGB和深度的原始时间戳（用于文件命名）
        self.rgb_depth_timestamps = []
        

        tstamp_image = image_data[:, 0].astype(np.float64)
        tstamp_depth = depth_data[:, 0].astype(np.float64)
        tstamp_pose = pose_data[:, 0].astype(np.float64)
        associations = self.associate_frames(
            tstamp_image, tstamp_depth, tstamp_pose)

        indicies = [0]
        for i in range(1, len(associations)):
            t0 = tstamp_image[associations[indicies[-1]][0]]
            t1 = tstamp_image[associations[i][0]]
            if t1 - t0 > 1.0 / frame_rate:
                indicies += [i]

        images, poses, depths, intrinsics = [], [], [], []
        inv_pose = None
        for ix in indicies:
            (i, j, k) = associations[ix]
            images += [os.path.join(datapath, image_data[i, 1])]
            depths += [os.path.join(datapath, depth_data[j, 1])]
            c2w = self.pose_matrix_from_quaternion(pose_vecs[k])
            
            # if ix == 0:
            #     print("pose_vecs[k]:",pose_vecs[k])
            #     print("c2w:",c2w)
            #     print(f"\n=== 第0帧关联信息 ===")
            #     # print(f"RGB图像索引: {i}, 时间戳: {tstamp_image[i]:.4f}")
            #     # print(f"Depth索引: {j}, 时间戳: {tstamp_depth[j]:.4f}")
            #     # print(f"Pose索引: {k}, 时间戳: {tstamp_pose[k]:.4f}")
            #     print(f"pose_vecs[k]: {pose_vecs[k]}")
            #     print(f"c2w:\n{c2w}")
            #     print("=" * 50)

            # print(f"RGB图像索引: {i}, 时间戳: {tstamp_image[i]}")
            # print(f"Depth索引: {j}, 时间戳: {tstamp_depth[j]}")
            # print(f"Pose索引: {k}, 时间戳: {tstamp_pose[k]}")

            # 保持原有的timestamp（后续程序会用）
            self.timestamp += [tstamp_pose[k]]
            # 新变量：存储RGB和深度的原始时间戳
            self.rgb_depth_timestamps += [{'rgb': tstamp_image[i], 'depth': tstamp_depth[j]}]
            # if inv_pose is None:
            #     inv_pose = np.linalg.inv(c2w)
            #     c2w = np.eye(4)
            # else:
            #     c2w = inv_pose@c2w
            c2w[:3, 1] *= -1
            c2w[:3, 2] *= -1
            c2w = torch.from_numpy(c2w).float()
            poses += [c2w]

        return images, depths, poses
    
    def __len__(self):
        return self.num_frames
    
    def __getitem__(self, index):
        color_path = self.color_paths[index]
        depth_path = self.depth_paths[index]

        color_data = cv2.imread(color_path)
        if '.png' in depth_path:
            depth_data = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        elif '.exr' in depth_path:
            raise NotImplementedError()
        if self.distortion is not None:
            K = as_intrinsics_matrix([self.config['cam']['fx'], 
                                      self.config['cam']['fy'],
                                      self.config['cam']['cx'], 
                                      self.config['cam']['cy']])
            color_data = cv2.undistort(color_data, K, self.distortion)
        
        depth_data = depth_data.astype(np.float32) / self.png_depth_scale * self.sc_factor

        H, W = depth_data.shape
        color_data = cv2.resize(color_data, (W, H), interpolation=cv2.INTER_AREA)

        if self.downsample_factor > 1:
            H = H // self.downsample_factor
            W = W // self.downsample_factor
            self.fx = self.fx // self.downsample_factor
            self.fy = self.fy // self.downsample_factor
            color_data = cv2.resize(color_data, (W, H), interpolation=cv2.INTER_AREA)
            depth_data = cv2.resize(depth_data, (W, H), interpolation=cv2.INTER_NEAREST)  

        color_data = cv2.cvtColor(color_data, cv2.COLOR_BGR2RGB)
        color_data = color_data / 255.

        if self.rays_d is None:
            self.rays_d =get_camera_rays(self.H, self.W, self.fx, self.fy, self.cx, self.cy)


        if self.crop_size is not None:
            # follow the pre-processing step in lietorch, actually is resize
            color_data_t = torch.from_numpy(color_data.astype(np.float32)).permute(2, 0, 1)
            color_data = F.interpolate(
                color_data_t[None], self.crop_size, mode='bilinear', align_corners=True)[0]
            depth_data = F.interpolate(
                torch.from_numpy(depth_data.astype(np.float32))[None, None], self.crop_size, mode='nearest')[0, 0]
            color_data = color_data.permute(1, 2, 0).contiguous()
        else:
            color_data = torch.from_numpy(color_data.astype(np.float32))
            depth_data = torch.from_numpy(depth_data.astype(np.float32))
        
        edge = self.config['cam']['crop_edge']
        if edge > 0:
            # crop image edge, there are invalid value on the edge of the color image
            if not torch.is_tensor(color_data):
                color_data = torch.from_numpy(color_data.astype(np.float32))
            if not torch.is_tensor(depth_data):
                depth_data = torch.from_numpy(depth_data.astype(np.float32))
            color_data = color_data[edge:-edge, edge:-edge]
            depth_data = depth_data[edge:-edge, edge:-edge]

        ret = {
            "frame_id": self.frame_ids[index],
            "c2w": self.poses[index],
            "rgb": color_data,
            "depth": depth_data,
            "direction": self.rays_d,
        }
        return ret


class RealsenseDataset(BaseDataset):
    def __init__(self, cfg, basedir, align=True, trainskip=1,
                 downsample_factor=1, translation=0.0,
                 sc_factor=1., crop=0, load=True):
        super(RealsenseDataset, self).__init__(cfg)

        self.config = cfg
        self.basedir = basedir
        self.trainskip = trainskip
        self.downsample_factor = downsample_factor
        self.translation = translation
        self.sc_factor = sc_factor
        self.crop = crop
        self.img_files = sorted(
            glob.glob(os.path.join(self.basedir, 'color', '*.jpg')))
        self.depth_paths = sorted(
            glob.glob(os.path.join(self.basedir, 'depth', '*.png')))

        self.rays_d = None
        self.frame_ids = range(0, len(self.img_files))
        self.num_frames = len(self.frame_ids)
        self.load_poses()

        if self.config['cam']['crop_edge'] > 0:
            self.H -= self.config['cam']['crop_edge']*2
            self.W -= self.config['cam']['crop_edge']*2
            self.cx -= self.config['cam']['crop_edge']
            self.cy -= self.config['cam']['crop_edge']

    def __len__(self):
        return self.num_frames

    def __getitem__(self, index):
        color_path = self.img_files[index]
        depth_path = self.depth_paths[index]

        color_data = cv2.imread(color_path)
        if '.png' in depth_path:
            depth_data = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        elif '.exr' in depth_path:
            raise NotImplementedError()
        if self.distortion is not None:
            raise NotImplementedError()

        color_data = cv2.cvtColor(color_data, cv2.COLOR_BGR2RGB)
        color_data = color_data / 255.
        depth_data = depth_data.astype(np.float32) / self.png_depth_scale * self.sc_factor

        H, W = depth_data.shape
        color_data = cv2.resize(color_data, (W, H))

        # TODO: this if statement was actually never used, and will break the program if used
        if self.downsample_factor > 1:
            H = H // self.downsample_factor
            W = W // self.downsample_factor
            self.fx = self.fx // self.downsample_factor
            self.fy = self.fy // self.downsample_factor
            color_data = cv2.resize(color_data, (W, H), interpolation=cv2.INTER_AREA)
            depth_data = cv2.resize(depth_data, (W, H), interpolation=cv2.INTER_NEAREST)

        edge = self.config['cam']['crop_edge']
        if edge > 0:
            # crop image edge, there are invalid value on the edge of the color image
            color_data = color_data[edge:-edge, edge:-edge]
            depth_data = depth_data[edge:-edge, edge:-edge]

        if self.rays_d is None:
            self.rays_d = get_camera_rays(self.H, self.W, self.fx, self.fy, self.cx, self.cy)

        color_data = torch.from_numpy(color_data.astype(np.float32))
        depth_data = torch.from_numpy(depth_data.astype(np.float32))

        ret = {
            "frame_id": self.frame_ids[index],
            "c2w":  self.poses[index],
            "rgb": color_data,
            "depth": depth_data,
            "direction": self.rays_d
        }

        return ret

    def load_poses(self):
        self.align_mat = np.loadtxt(os.path.join(self.basedir, "align_mat.txt"))
        self.poses = []
        path = os.path.join(self.basedir, "scene/trajectory.log")
        if os.path.exists(path):
            with open(path) as f:
                content = f.readlines()
                # Load .log file.
                for i in range(0, len(content), 5):
                    # format %d (src) %d (tgt) %f (fitness)
                    data = list(map(float, content[i].strip().split(' ')))
                    ids = (int(data[0]), int(data[1]))
                    fitness = data[2]

                    # format %f x 16
                    c2w = np.array(list(map(float, (''.join(content[i + 1:i + 5])).strip().split()))).reshape((4, 4))
                    # align
                    c2w = self.align_mat @ c2w
                    # To OpenGL
                    c2w[:3, 1] *= -1
                    c2w[:3, 2] *= -1
                    c2w = torch.from_numpy(c2w).float()
                    self.poses.append(c2w)
        else:
            for i in range(self.num_frames):
                c2w = self.align_mat
                c2w = torch.from_numpy(c2w).float()
                self.poses.append(c2w)
