"""
Cull mesh by removing points not visible in any camera view.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from tqdm import tqdm


def cull_mesh(mesh_file, config, dataset, device, estimate_c2w_list=None, output_file=None):
    """
    Cull the mesh by removing the points that are not visible in any of the frames.
    
    Args:
        mesh_file (str): path to the mesh file
        config (dict): CHOW-SLAM configuration
        dataset: CHOW-SLAM dataset object
        device: torch device
        estimate_c2w_list: list of estimated camera poses, if None uses ground truth
        output_file: optional output path. By default appends ``_culled``.
    """
    eval_rec = config['mesh'].get('eval_rec', False)
    truncation = config['training']['truncation'] * config['data']['sc_factor']
    
    H = config['cam']['H']
    W = config['cam']['W']
    fx = config['cam']['fx']
    fy = config['cam']['fy']
    cx = config['cam']['cx']
    cy = config['cam']['cy']
    
    if estimate_c2w_list is not None:
        n_imgs = len(estimate_c2w_list)
    else:
        n_imgs = len(dataset)
    
    mesh = trimesh.load(mesh_file, process=False)
    pc = mesh.vertices
    
    whole_mask = np.ones(pc.shape[0]).astype('bool')
    
    for i in tqdm(range(0, n_imgs, 1), desc="Culling mesh"):
        frame = dataset[i]
        depth = frame['depth'].to(device)
        c2w = frame['c2w'].to(device)
        
        if estimate_c2w_list is not None:
            c2w = estimate_c2w_list[i].to(device)
        
        # 处理深度维度
        if depth.dim() == 3:
            depth = depth.squeeze(-1)  # [H, W]
        
        points = torch.from_numpy(pc.copy()).to(device).float()
        
        w2c = torch.inverse(c2w)
        K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]], 
                         device=device, dtype=torch.float32)
        
        ones = torch.ones(points.shape[0], 1, device=device)
        homo_points = torch.cat([points, ones], dim=1).reshape(-1, 4, 1)
        
        cam_cord_homo = w2c @ homo_points
        cam_cord = cam_cord_homo[:, :3]
        
        cam_cord[:, 0] *= -1
        uv = K @ cam_cord
        z = uv[:, -1:] + 1e-5
        uv = uv[:, :2] / z
        uv = uv.squeeze(-1)
        
        grid = uv[None, None].clone()
        grid[..., 0] = grid[..., 0] / W
        grid[..., 1] = grid[..., 1] / H
        grid = 2 * grid - 1
        
        depth_samples = F.grid_sample(
            depth[None, None], grid, 
            padding_mode='zeros', 
            align_corners=True
        ).squeeze()
        
        edge = 0
        if eval_rec:
            mask = ((depth_samples + truncation >= -z[:, 0, 0]) & 
                    (0 <= -z[:, 0, 0]) & 
                    (uv[:, 0] < W - edge) & (uv[:, 0] > edge) & 
                    (uv[:, 1] < H - edge) & (uv[:, 1] > edge))
        else:
            mask = ((0 <= -z[:, 0, 0]) & 
                    (uv[:, 0] < W - edge) & (uv[:, 0] > edge) & 
                    (uv[:, 1] < H - edge) & (uv[:, 1] > edge))
        
        mask = mask.cpu().numpy()
        whole_mask &= ~mask
    
    face_mask = whole_mask[mesh.faces].all(axis=1)
    mesh.update_faces(~face_mask)
    mesh.remove_unreferenced_vertices()
    mesh.process(validate=False)
    
    # 生成输出文件名
    if output_file is None:
        mesh_ext = mesh_file.split('.')[-1]
        output_file = mesh_file[:-len(mesh_ext) - 1] + '_culled.' + mesh_ext
    
    mesh.export(output_file)
    print(f"Culled mesh saved to: {output_file}")
    
    return output_file


def cull_mesh_chowslam(
    mesh_file,
    config,
    dataset,
    output_file=None,
    estimate_c2w_list=None,
    max_frames=None,
    remove_occlusion=True,
    virtual_cameras=True,
    virt_cam_path=None,
    skip=2,
    eps=0.03,
    th_obs=0,
    platform='egl',
):
    """Cull a visualization mesh using the official CHOW-SLAM evaluation strategy."""
    if output_file is None:
        mesh_ext = mesh_file.split('.')[-1]
        output_file = mesh_file[:-len(mesh_ext) - 1] + '_culled.' + mesh_ext
    if virtual_cameras and (virt_cam_path is None or not os.path.isdir(virt_cam_path)):
        raise FileNotFoundError(
            'CHOW-SLAM virtual-camera culling requires an existing virtual camera '
            f'directory, got: {virt_cam_path}'
        )

    os.environ.setdefault('PYOPENGL_PLATFORM', platform)
    from cull_mesh import cull_one_mesh

    if estimate_c2w_list is None:
        poses = getattr(dataset, 'poses', None)
        if poses is None:
            poses = [dataset[i]['c2w'] for i in range(len(dataset))]
    else:
        poses = estimate_c2w_list
    if max_frames is not None:
        poses = poses[:int(max_frames)]
    skip = max(1, int(skip))
    c2w_list = [
        pose.detach().cpu().numpy().astype(np.float32)
        if torch.is_tensor(pose)
        else np.asarray(pose, dtype=np.float32)
        for pose in poses[::skip]
    ]
    if not c2w_list:
        raise ValueError('CHOW-SLAM culling requires at least one camera pose.')

    print(
        '[Visualizer] Applying CHOW-SLAM culling '
        f'(poses={len(c2w_list)}, virtual_cameras={bool(virtual_cameras)}, '
        f'path={virt_cam_path}).'
    )
    cull_one_mesh(
        config,
        c2w_list,
        mesh_file,
        output_file,
        save_unseen=False,
        remove_occlusion=bool(remove_occlusion),
        scene_bounds=None,
        eps=float(eps),
        th_obs=int(th_obs),
        silent=True,
        platform=platform,
        virtual_cameras=bool(virtual_cameras),
        virt_cam_path=virt_cam_path,
    )
    print(f'Culled mesh saved to: {output_file}')
    return output_file
