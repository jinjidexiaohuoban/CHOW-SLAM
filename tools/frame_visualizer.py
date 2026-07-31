import os

import numpy as np
import torch


def render_model_frame(model, config, dataset, device, batch, c2w):
    """Render a full RGB-D frame from a supplied camera pose."""
    if c2w.dim() == 3:
        c2w = c2w[0]
    c2w = c2w.to(device)
    rays_d_cam = batch['direction'].squeeze(0).reshape(-1, 3).to(device)
    target_depth = batch['depth'].squeeze(0).reshape(-1, 1).to(device)
    rays_o = c2w[:3, -1].expand(rays_d_cam.shape[0], -1).contiguous()
    rays_d = torch.sum(rays_d_cam[..., None, :] * c2w[:3, :3], -1)
    rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)

    rendered = {'rgb': [], 'depth': []}
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, rays_o.shape[0], 1024 * 8):
                end = start + 1024 * 8
                ret = model.render_sdfrays(
                    rays_o[start:end],
                    rays_d[start:end],
                    target_depth[start:end],
                    white_bkgd=config['training']['white_bkgd'],
                    render=True,
                )
                rendered['rgb'].append(ret['rgb'])
                rendered['depth'].append(ret['depth'])
    finally:
        if was_training:
            model.train()

    height, width = dataset.H, dataset.W
    rgb = torch.cat(rendered['rgb'], dim=0).reshape(height, width, 3)
    depth = torch.cat(rendered['depth'], dim=0).reshape(height, width)
    return rgb, depth


def save_frame_panel(batch, rendered_rgb, rendered_depth, output_dir, frame_id, iteration):
    """Save a NICE-SLAM-style two-row RGB-D diagnostic panel."""
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/chowslam_matplotlib')
    os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)
    import matplotlib

    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)
    gt_rgb = batch['rgb'].squeeze(0).detach().cpu().numpy()
    gt_depth = np.squeeze(batch['depth'].squeeze(0).detach().cpu().numpy())
    rgb = rendered_rgb.detach().cpu().numpy()
    depth = np.squeeze(rendered_depth.detach().cpu().numpy())
    if gt_rgb.max() > 1.0:
        gt_rgb = gt_rgb / 255.0

    gt_rgb = np.clip(gt_rgb, 0.0, 1.0)
    rgb = np.clip(rgb, 0.0, 1.0)
    valid = np.isfinite(gt_depth) & (gt_depth > 0)
    depth_residual = np.abs(gt_depth - depth)
    rgb_residual = np.abs(gt_rgb - rgb)
    depth_residual[~valid] = 0.0
    rgb_residual[~valid] = 0.0
    max_depth = float(gt_depth[valid].max()) if valid.any() else 1.0

    fig, axes = plt.subplots(2, 3, figsize=(9, 5.5))
    panels = (
        (gt_depth, 'Input Depth', 'plasma', 0.0, max_depth),
        (depth, 'Generated Depth', 'plasma', 0.0, max_depth),
        (depth_residual, 'Depth Residual', 'plasma', 0.0, max_depth),
        (gt_rgb, 'Input RGB', None, None, None),
        (rgb, 'Generated RGB', None, None, None),
        (np.clip(rgb_residual, 0.0, 1.0), 'RGB Residual', None, None, None),
    )
    for axis, (image, title, cmap, vmin, vmax) in zip(axes.flat, panels):
        axis.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.tight_layout()
    save_path = os.path.join(output_dir, f'{int(frame_id):05d}_{int(iteration):04d}.jpg')
    fig.savefig(save_path, bbox_inches='tight', pad_inches=0.2)
    plt.close(fig)
    print(f'[Visualizer] Saved frame panel at {save_path}')
    return save_path
