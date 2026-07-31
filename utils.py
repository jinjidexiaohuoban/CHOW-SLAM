import os
import torch
import numpy as np
import trimesh
import imageio
import cv2
import marching_cubes as mcubes
from matplotlib import pyplot as plt

#### GO-Surf ####
def coordinates(voxel_dim, device: torch.device, flatten=True):
    if type(voxel_dim) is int:
        nx = ny = nz = voxel_dim
    else:
        nx, ny, nz = voxel_dim[0], voxel_dim[1], voxel_dim[2]
    x = torch.arange(0, nx, dtype=torch.long, device=device)
    y = torch.arange(0, ny, dtype=torch.long, device=device)
    z = torch.arange(0, nz, dtype=torch.long, device=device)
    x, y, z = torch.meshgrid(x, y, z, indexing="ij")

    if not flatten:
        return torch.stack([x, y, z], dim=-1)

    return torch.stack((x.flatten(), y.flatten(), z.flatten()))
#### ####

def getVoxels(x_max, x_min, y_max, y_min, z_max, z_min, voxel_size=None, resolution=None):

    if not isinstance(x_max, float):
        x_max = float(x_max)
        x_min = float(x_min)
        y_max = float(y_max)
        y_min = float(y_min)
        z_max = float(z_max)
        z_min = float(z_min)
    
    if voxel_size is not None:
        Nx = round((x_max - x_min) / voxel_size + 0.0005)
        Ny = round((y_max - y_min) / voxel_size + 0.0005)
        Nz = round((z_max - z_min) / voxel_size + 0.0005)

        tx = torch.linspace(x_min, x_max, Nx + 1)
        ty = torch.linspace(y_min, y_max, Ny + 1)
        tz = torch.linspace(z_min, z_max, Nz + 1)
    else:
        tx = torch.linspace(x_min, x_max, resolution)
        ty = torch.linspace(y_min, y_max,resolution)
        tz = torch.linspace(z_min, z_max, resolution)


    return tx, ty, tz

def get_batch_query_fn(query_fn, num_args=1, device=None):

    if num_args == 1:
        fn = lambda f, i0, i1: query_fn(f[i0:i1, None, :].to(device))
    else:
        fn = lambda f, f1, i0, i1: query_fn(f[i0:i1, None, :].to(device), f1[i0:i1, :].to(device))


    return fn

#### NeuralRGBD ####
@torch.no_grad()
def extract_mesh(query_fn, config, bounding_box, marching_cube_bound=None, color_func = None, voxel_size=None, resolution=None, isolevel=0.0, scene_name='', mesh_savepath=''):
    '''
    Extracts mesh from the scene model using marching cubes (Adapted from NeuralRGBD)
    '''
    # Query network on dense 3d grid of points
    if marching_cube_bound is None:
        marching_cube_bound = bounding_box

    x_min, y_min, z_min = marching_cube_bound[:, 0]
    x_max, y_max, z_max = marching_cube_bound[:, 1]

    tx, ty, tz = getVoxels(x_max, x_min, y_max, y_min, z_max, z_min, voxel_size, resolution)
    query_pts = torch.stack(torch.meshgrid(tx, ty, tz, indexing='ij'), -1).to(torch.float32)

    
    sh = query_pts.shape
    flat = query_pts.reshape([-1, 3])
    bounding_box_cpu = bounding_box.cpu()

    if config['grid']['tcnn_encoding']:
        flat = (flat - bounding_box_cpu[:, 0]) / (bounding_box_cpu[:, 1] - bounding_box_cpu[:, 0])

    fn = get_batch_query_fn(query_fn, device=bounding_box.device)

    chunk = 1024 * 64
    raw = [fn(flat, i, i + chunk).cpu().data.numpy() for i in range(0, flat.shape[0], chunk)]
    
    raw = np.concatenate(raw, 0).astype(np.float32)
    raw = np.reshape(raw, list(sh[:-1]) + [-1])
    

    print('Running Marching Cubes')
    vertices, triangles = mcubes.marching_cubes(raw.squeeze(), isolevel, truncation=3.0)
    print('done', vertices.shape, triangles.shape)

    if vertices.shape[0] == 0 or triangles.shape[0] == 0:
        mesh = trimesh.Trimesh(
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.int64),
            process=False,
        )
        if mesh_savepath:
            mesh_dir = os.path.split(mesh_savepath)[0]
            if mesh_dir:
                os.makedirs(mesh_dir, exist_ok=True)
            mesh.export(mesh_savepath)
        print('Mesh empty, saved empty mesh')
        return mesh

    # normalize vertex positions
    vertices[:, :3] /= np.array([[tx.shape[0] - 1, ty.shape[0] - 1, tz.shape[0] - 1]])

    # Rescale and translate
    tx = tx.cpu().data.numpy()
    ty = ty.cpu().data.numpy()
    tz = tz.cpu().data.numpy()
    
    scale = np.array([tx[-1] - tx[0], ty[-1] - ty[0], tz[-1] - tz[0]])
    offset = np.array([tx[0], ty[0], tz[0]])
    vertices[:, :3] = scale[np.newaxis, :] * vertices[:, :3] + offset

    # Transform to metric units
    vertices[:, :3] = vertices[:, :3] / config['data']['sc_factor'] - config['data']['translation']


    if color_func is not None and not config['mesh']['render_color']:
        if config['grid']['tcnn_encoding']:
            vert_flat = (torch.from_numpy(vertices).to(bounding_box) - bounding_box[:, 0]) / (bounding_box[:, 1] - bounding_box[:, 0])
        else:
            vert_flat = torch.from_numpy(vertices).to(bounding_box)


        fn_color = get_batch_query_fn(color_func, 1)

        chunk = 1024 * 64
        raw = [fn_color(vert_flat,  i, i + chunk).cpu().data.numpy() for i in range(0, vert_flat.shape[0], chunk)]

        sh = vert_flat.shape
        
        raw = np.concatenate(raw, 0).astype(np.float32)
        color = np.reshape(raw, list(sh[:-1]) + [-1])
        mesh = trimesh.Trimesh(vertices, triangles, process=False, vertex_colors=color)
    
    elif color_func is not None and config['mesh']['render_color']:
        print('rendering surface color')
        mesh = trimesh.Trimesh(vertices, triangles, process=False)
        vertex_normals = torch.from_numpy(mesh.vertex_normals)
        fn_color = get_batch_query_fn(color_func, 2, device=bounding_box.device)
        raw = [fn_color(torch.from_numpy(vertices), vertex_normals,  i, i + chunk).cpu().data.numpy() for i in range(0, vertices.shape[0], chunk)]

        sh = vertex_normals.shape
        
        raw = np.concatenate(raw, 0).astype(np.float32)
        color = np.reshape(raw, list(sh[:-1]) + [-1])
        mesh = trimesh.Trimesh(vertices, triangles, process=False, vertex_colors=color)

    else:
        # Create mesh
        mesh = trimesh.Trimesh(vertices, triangles, process=False)

    
    os.makedirs(os.path.split(mesh_savepath)[0], exist_ok=True)
    mesh.export(mesh_savepath)

    print('Mesh saved')
    return mesh


#### SimpleRecon ####
def colormap_image(
        image_1hw,
        mask_1hw=None,
        invalid_color=(0.0, 0, 0.0),
        flip=True,
        vmin=None,
        vmax=None,
        return_vminvmax=False,
        colormap="turbo",
):
    """
    Colormaps a one channel tensor using a matplotlib colormap.
    Args:
        image_1hw: the tensor to colomap.
        mask_1hw: an optional float mask where 1.0 donates valid pixels.
        colormap: the colormap to use. Default is turbo.
        invalid_color: the color to use for invalid pixels.
        flip: should we flip the colormap? True by default.
        vmin: if provided uses this as the minimum when normalizing the tensor.
        vmax: if provided uses this as the maximum when normalizing the tensor.
            When either of vmin or vmax are None, they are computed from the
            tensor.
        return_vminvmax: when true, returns vmin and vmax.
    Returns:
        image_cm_3hw: image of the colormapped tensor.
        vmin, vmax: returned when return_vminvmax is true.
    """
    valid_vals = image_1hw if mask_1hw is None else image_1hw[mask_1hw.bool()]
    if vmin is None:
        vmin = valid_vals.min()
    if vmax is None:
        vmax = valid_vals.max()

    cmap = torch.Tensor(
        plt.cm.get_cmap(colormap)(
            torch.linspace(0, 1, 256)
        )[:, :3]
    ).to(image_1hw.device)
    if flip:
        cmap = torch.flip(cmap, (0,))

    h, w = image_1hw.shape[1:]

    image_norm_1hw = (image_1hw - vmin) / (vmax - vmin)
    image_int_1hw = (torch.clamp(image_norm_1hw * 255, 0, 255)).byte().long()

    image_cm_3hw = cmap[image_int_1hw.flatten(start_dim=1)
    ].permute([0, 2, 1]).view([-1, h, w])

    if mask_1hw is not None:
        invalid_color = torch.Tensor(invalid_color).view(3, 1, 1).to(image_1hw.device)
        image_cm_3hw = image_cm_3hw * mask_1hw + invalid_color * (1 - mask_1hw)

    if return_vminvmax:
        return image_cm_3hw, vmin, vmax
    else:
        return image_cm_3hw


def compute_psnr(pred, target):
    """
    计算真实的全图PSNR
    Args:
        pred: 预测图像 [H, W, 3] 或 [N, 3]，范围[0,1]
        target: 目标图像 [H, W, 3] 或 [N, 3]，范围[0,1]
    Returns:
        psnr: float
    """
    if isinstance(pred, np.ndarray):
        pred = torch.from_numpy(pred).float()
    if isinstance(target, np.ndarray):
        target = torch.from_numpy(target).float()
    
    # 确保在[0,1]范围
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)
    
    mse = ((pred - target) ** 2).mean()
    if mse == 0:
        return float('inf')
    psnr = -10.0 * torch.log10(mse)
    return psnr.item()


def save_image(config,loader,save_path=None, name=None, write_video=True, render_func=None):
    if save_path is None:
        save_path = os.path.join(config['data']['output'], config['data']['exp_name'],'results')
    
    original_path = config['data']['output']
    new_value = original_path.replace("output/", "").replace("/", "_")

    if name is None:
        name = f'{new_value}'
    
    os.makedirs(save_path, exist_ok=True)
    print('Results saved to', save_path)
    
    # PSNR统计
    psnr_list = []

    if write_video:
        all_preds = []
        all_preds_depth = []
    
    with torch.no_grad():
        for i, batch in enumerate(loader):
                    
            preds, preds_depth = render_func(batch,i)
            
            # 计算真实全图PSNR
            target_rgb = batch['rgb'].squeeze(0)  # [H, W, 3]
            if target_rgb.max() > 1.0:
                target_rgb = target_rgb / 255.0
            frame_psnr = compute_psnr(preds.detach().cpu(), target_rgb.cpu())
            psnr_list.append(frame_psnr)
            print(f"Frame {i}: PSNR = {frame_psnr:.4f} dB")

            pred_np = preds.detach().cpu().numpy()
            pred_np = (pred_np * 255).astype(np.uint8)  

            # print("pred_np",pred_np.shape)

            # Pred Depth
            depth_np = preds_depth.detach().cpu().numpy()
            depth_np = (depth_np / config['data']['sc_factor'] * config['cam']['png_depth_scale'])
            depth_np = (depth_np - np.min(depth_np)) / (np.max(depth_np) - np.min(depth_np) + 1e-6)
            depth_np = (depth_np * 255).astype(np.uint8)

            if write_video:
                all_preds.append(pred_np)
                all_preds_depth.append(depth_np)
            else:
                # 根据config判断数据集类型
                if config['dataset'].lower() == 'tum' and hasattr(loader.dataset, 'rgb_depth_timestamps'):
                    # TUM数据集：从dataset中获取RGB和深度的原始时间戳
                    ts = loader.dataset.rgb_depth_timestamps[i]
                    rgb_ts = ts['rgb']
                    depth_ts = ts['depth']
                    filename_rgb = f'{name}_{rgb_ts:.6f}_rgb.png'
                    filename_depth = f'{name}_{depth_ts:.6f}_depth.png'
                else:
                    # 其他数据集：使用顺序编号
                    filename_rgb = f'{name}_{i:04d}_rgb.png'
                    filename_depth = f'{name}_{i:04d}_depth.png'
                
                cv2.imwrite(os.path.join(save_path, filename_rgb), cv2.cvtColor(pred_np, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(save_path, filename_depth), depth_np)
    if write_video:
        # all_preds = np.stack(all_preds, axis=0) # [N, H, W, 3]
        # all_preds_depth = np.stack(all_preds_depth, axis=0) # [N, H, W]

        # # fix ffmpeg not divisible by 2
        # all_preds = np.pad(all_preds, ((0, 0), (0, 1 if all_preds.shape[1] % 2 != 0 else 0), (0, 1 if all_preds.shape[2] % 2 != 0 else 0), (0, 0)))
        # all_preds_depth = np.pad(all_preds_depth, ((0, 0), (0, 1 if all_preds_depth.shape[1] % 2 != 0 else 0), (0, 1 if all_preds_depth.shape[2] % 2 != 0 else 0)))

        # imageio.mimwrite(os.path.join(save_path, f'{name}_rgb.mp4'), all_preds, fps=24, quality=8, macro_block_size=1)
        # imageio.mimwrite(os.path.join(save_path, f'{name}_depth.mp4'), all_preds_depth, fps=24, quality=8, macro_block_size=1)

        if len(all_preds) == 0:
            print("[Error] No valid frames were rendered. Skipping video writing.")
            return

        all_preds = np.stack(all_preds, axis=0)        # [N, H, W, 3]
        all_preds_depth = np.stack(all_preds_depth, axis=0)  # [N, H, W]
        print("all_preds.ndim",all_preds.ndim)

        if len(all_preds.shape) != 4 or all_preds.shape[-1] != 3:
            raise ValueError(f"Invalid shape for all_preds: {all_preds.shape}")

        # Fix ffmpeg not divisible by 2
        if all_preds.ndim == 4:
            pad_h = 1 if all_preds.shape[1] % 2 != 0 else 0
            pad_w = 1 if all_preds.shape[2] % 2 != 0 else 0
            all_preds = np.pad(all_preds, ((0, 0), (0, pad_h), (0, pad_w), (0, 0)))
        
        if all_preds_depth.ndim == 3:
            pad_h = 1 if all_preds_depth.shape[1] % 2 != 0 else 0
            pad_w = 1 if all_preds_depth.shape[2] % 2 != 0 else 0
            all_preds_depth = np.pad(all_preds_depth, ((0, 0), (0, pad_h), (0, pad_w)))

        imageio.mimwrite(os.path.join(save_path, f'{name}_rgb.mp4'), all_preds, fps=24, quality=8, macro_block_size=1)
        imageio.mimwrite(os.path.join(save_path, f'{name}_depth.mp4'), all_preds_depth, fps=24, quality=8, macro_block_size=1)

        print(f"[Info] Video saved: {os.path.join(save_path, f'{name}_rgb.mp4')}")
        print(f"[Info] Video saved: {os.path.join(save_path, f'{name}_depth.mp4')}")


    # 输出平均PSNR统计
    if len(psnr_list) > 0:
        avg_psnr = sum(psnr_list) / len(psnr_list)
        print(f"\n========== PSNR Statistics ==========")
        print(f"Average PSNR: {avg_psnr:.4f} dB")
        print(f"Min PSNR: {min(psnr_list):.4f} dB")
        print(f"Max PSNR: {max(psnr_list):.4f} dB")
        print(f"Total frames: {len(psnr_list)}")
        print(f"====================================\n")
        
        # 保存PSNR结果到文件
        psnr_file = os.path.join(save_path, 'psnr_results.txt')
        with open(psnr_file, 'w') as f:
            f.write(f"Average PSNR: {avg_psnr:.4f} dB\n")
            f.write(f"Min PSNR: {min(psnr_list):.4f} dB\n")
            f.write(f"Max PSNR: {max(psnr_list):.4f} dB\n")
            f.write(f"Total frames: {len(psnr_list)}\n\n")
            f.write("Per-frame PSNR:\n")
            for i, p in enumerate(psnr_list):
                f.write(f"Frame {i}: {p:.4f} dB\n")
        print(f"PSNR results saved to: {psnr_file}")
    
    print("Finished solve results.")


# def save_single_frame(config, batch, frame_id, render_func, save_path=None, name_prefix=None):
#     """
#     渲染并保存单帧图像
#     Args:
#         config: 配置字典
#         batch: 单帧数据batch
#         frame_id: 帧ID
#         render_func: 渲染函数
#         save_path: 保存路径，默认为None会自动生成
#         name_prefix: 文件名前缀，默认为None会自动生成
#     """
#     if save_path is None:
#         save_path = os.path.join(config['data']['output'], config['data']['exp_name'], 'tracking_frames')
    
#     if name_prefix is None:
#         original_path = config['data']['output']
#         name_prefix = original_path.replace("output/", "").replace("/", "_")
    
#     os.makedirs(save_path, exist_ok=True)
    
#     with torch.no_grad():
#         # 渲染单帧 - 使用render_results函数
#         preds, preds_depth = render_func(batch, frame_id)
        
#         # 应用高斯滤波降噪到RGB图像
#         if preds.dim() == 3:  # [H, W, 3]
#             preds_smooth = torch.zeros_like(preds)
#             for c in range(3):
#                 # 简单的3x3高斯核
#                 kernel = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32) / 16.0
#                 kernel = kernel.to(preds.device)
                
#                 # 对每个通道应用卷积
#                 channel = preds[:, :, c]
#                 if channel.shape[0] > 2 and channel.shape[1] > 2:
#                     # 简单的边界处理
#                     padded = torch.nn.functional.pad(channel.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode='reflect')
#                     smoothed = torch.nn.functional.conv2d(padded, kernel.unsqueeze(0).unsqueeze(0), padding=0)
#                     preds_smooth[:, :, c] = smoothed.squeeze()
#                 else:
#                     preds_smooth[:, :, c] = channel
#             preds = preds_smooth
        
#         # 处理RGB图像
#         pred_np = preds.detach().cpu().numpy()
#         pred_np = np.clip(pred_np, 0, 1)  # 确保值在[0,1]范围内
#         pred_np = (pred_np * 255).astype(np.uint8)
        
#         # 处理深度图像 - 应用中值滤波
#         depth_np = preds_depth.detach().cpu().numpy()
#         depth_np = (depth_np / config['data']['sc_factor'] * config['cam']['png_depth_scale'])
        
#         # 深度图归一化前先去除异常值
#         depth_valid = depth_np[depth_np > 0]
#         if len(depth_valid) > 0:
#             depth_min, depth_max = np.percentile(depth_valid, [5, 95])  # 使用5-95百分位数
#             depth_np = np.clip(depth_np, depth_min, depth_max)
#             depth_np = (depth_np - depth_min) / (depth_max - depth_min + 1e-6)
#         else:
#             depth_np = (depth_np - np.min(depth_np)) / (np.max(depth_np) - np.min(depth_np) + 1e-6)
        
#         depth_np = (depth_np * 255).astype(np.uint8)
        
#         # 保存图像
#         rgb_filename = os.path.join(save_path, f'{name_prefix}_frame_{frame_id:04d}_rgb.png')
#         depth_filename = os.path.join(save_path, f'{name_prefix}_frame_{frame_id:04d}_depth.png')
        
#         cv2.imwrite(rgb_filename, cv2.cvtColor(pred_np, cv2.COLOR_RGB2BGR))
#         cv2.imwrite(depth_filename, depth_np)
        
#         print(f"✅ Frame {frame_id} rendered and saved (with denoising):")
#         print(f"   RGB: {rgb_filename}")
#         print(f"   Depth: {depth_filename}")
            


def save_single_frame(config, batch, frame_id, render_func, save_path=None, name_prefix=None):
    """
    渲染并保存单帧图像
    Args:
        config: 配置字典
        batch: 单帧数据batch
        frame_id: 帧ID
        render_func: 渲染函数
        save_path: 保存路径，默认为None会自动生成
        name_prefix: 文件名前缀，默认为None会自动生成
    """
    if save_path is None:
        save_path = os.path.join(config['data']['output'], config['data']['exp_name'], 'tracking_frames')
    
    if name_prefix is None:
        original_path = config['data']['output']
        name_prefix = original_path.replace("output/", "").replace("/", "_")
    
    os.makedirs(save_path, exist_ok=True)

    with torch.no_grad():
        preds, preds_depth = render_func(batch, frame_id)
        pred_np = preds.detach().cpu().numpy()
        pred_np = np.clip(pred_np, 0, 1)  # 确保值在[0,1]范围内
        pred_np = (pred_np * 255).astype(np.uint8)
        
        # 处理深度图像 - 应用中值滤波
        depth_np = preds_depth.detach().cpu().numpy()
        depth_np = (depth_np / config['data']['sc_factor'] * config['cam']['png_depth_scale'])
        
        
        depth_np = (depth_np - np.min(depth_np)) / (np.max(depth_np) - np.min(depth_np) + 1e-6)
        
        depth_np = (depth_np * 255).astype(np.uint8)
        
        # 保存图像
        rgb_filename = os.path.join(save_path, f'{name_prefix}_frame_{frame_id:04d}_rgb.png')
        depth_filename = os.path.join(save_path, f'{name_prefix}_frame_{frame_id:04d}_depth.png')
        
        cv2.imwrite(rgb_filename, cv2.cvtColor(pred_np, cv2.COLOR_RGB2BGR))
        cv2.imwrite(depth_filename, depth_np)
        
        print(f"✅ Frame {frame_id} rendered and saved:")
        print(f"   RGB: {rgb_filename}")
        print(f"   Depth: {depth_filename}")
