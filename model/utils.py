# package imports
import torch
import torch.nn.functional as F
import torch.nn as nn
from math import exp, log, floor
import random
import math
import numpy as np


def mse2psnr(x):
    '''
    MSE to PSNR
    '''
    return -10. * torch.log(x) / torch.log(torch.Tensor([10.])).to(x)


def smoothl12psnr(smooth_l1_loss: torch.Tensor,
                  beta: float = 1.0,
                  max_val: float = 1.0,
                  eps: float = 1e-8) -> torch.Tensor:
    """
    将 SmoothL1Loss 转换为 PSNR。
    
    参数:
        smooth_l1_loss: 由 nn.SmoothL1Loss(reduction='mean') 得到的标量 loss。
        beta: SmoothL1 中的 beta 参数(PyTorch 默认 1.0).
        max_val: 像素最大可能值（归一化后通常为 1.0,8-bit 图像可设 255).
        eps: 防止除零的小量。
    
    返回:
        psnr: 对应的 PSNR 值（单位 dB).
    """
    # 对应两种情况反算 MSE
    # 小误差段
    small_mask = smooth_l1_loss < beta
    mse_small = 2 * beta * smooth_l1_loss
    # 大误差段
    mse_large = (smooth_l1_loss + 0.5 * beta) ** 2
    
    # 合并
    mse = torch.where(small_mask, mse_small, mse_large)
    
    # PSNR 计算
    psnr = 10.0 * torch.log10((max_val ** 2) / (mse + eps))
    return psnr

def coordinates(voxel_dim, device: torch.device):
    '''
    Params: voxel_dim: int or tuple of int
    Return: coordinates of the voxel grid
    '''
    if type(voxel_dim) is int:
        nx = ny = nz = voxel_dim
    else:
        nx, ny, nz = voxel_dim[0], voxel_dim[1], voxel_dim[2]
    x = torch.arange(0, nx, dtype=torch.long, device=device)
    y = torch.arange(0, ny, dtype=torch.long, device=device)
    z = torch.arange(0, nz, dtype=torch.long, device=device)
    x, y, z = torch.meshgrid(x, y, z, indexing="ij")

    return torch.stack((x.flatten(), y.flatten(), z.flatten()))


def sample_pdf(bins, weights, N_importance, det=False, eps=1e-5):
    '''
    Params:
        bins: torch.Tensor, (Bs, N_samples)
        weights: torch.Tensor, (Bs, N_samples)
        N_importance: int
    Return:
        samples: torch.Tensor, (Bs, N_importance)
    '''
    # device = weights.get_device()
    device = weights.device

    # 重新构造中点 bins（mid-points of z_vals）
    bins = 0.5 * (bins[..., :-1] + bins[..., 1:])  # shape: (Bs, N_samples-1)
    # Get pdf
    weights = weights + 1e-5  # prevent nans
    pdf = weights / torch.sum(weights, -1, keepdim=True) # Bs, N_samples-2
    cdf = torch.cumsum(pdf, -1) 
    cdf = torch.cat([torch.zeros_like(cdf[..., :1], device=device), cdf], -1) # Bs, N_samples-1
    # Take uniform samples
    if det:
        u = torch.linspace(0. + 0.5 / N_importance, 1. - 0.5 / N_importance, steps=N_importance, device=device)
        u = u.expand(list(cdf.shape[:-1]) + [N_importance])
    else:
        u = torch.rand(list(cdf.shape[:-1]) + [N_importance], device=device)

    # Invert CDF
    u = u.contiguous()
    inds = torch.searchsorted(cdf, u, right=True)
    below = torch.max(torch.zeros_like(inds - 1), inds - 1)
    above = torch.min((cdf.shape[-1] - 1) * torch.ones_like(inds), inds)
    inds_g = torch.stack([below, above], -1)  # (batch, N_samples, 2)

    matched_shape = [inds_g.shape[0], inds_g.shape[1], cdf.shape[-1]]
    cdf_g = torch.gather(cdf.unsqueeze(1).expand(matched_shape), 2, inds_g)
    bins_g = torch.gather(bins.unsqueeze(1).expand(matched_shape), 2, inds_g)

    denom = (cdf_g[..., 1] - cdf_g[..., 0])
    denom = torch.where(denom < 1e-5, torch.ones_like(denom, device=device), denom)
    t = (u - cdf_g[..., 0]) / denom
    samples = bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])

    return samples



def sample_merfpdf(bins, weights, T, perturb=False):
    # bins: [N, T0+1]
    # weights: [N, T0]
    # return: [N, T]
    
    N, T0 = weights.shape
    weights = weights + 0.01  # prevent NaNs
    weights_sum = torch.sum(weights, -1, keepdim=True) # [N, 1]
    pdf = weights / weights_sum
    cdf = torch.cumsum(pdf, -1).clamp(max=1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], -1) # [N, T+1]
    
    u = torch.linspace(0.5 / T, 1 - 0.5 / T, steps=T).to(weights.device)
    u = u.expand(N, T)

    if perturb:
        u = u + (torch.rand_like(u) - 0.5) / T
        
    u = u.contiguous()

    inds = torch.searchsorted(cdf, u, right=True) # [N, t]

    below = torch.clamp(inds - 1, 0, T0)
    above = torch.clamp(inds, 0, T0)

    cdf_g0 = torch.gather(cdf, -1, below)
    cdf_g1 = torch.gather(cdf, -1, above)
    bins_g0 = torch.gather(bins, -1, below)
    bins_g1 = torch.gather(bins, -1, above)

    bins_t = torch.clamp(torch.nan_to_num((u - cdf_g0) / (cdf_g1 - cdf_g0)), 0, 1) # [N, t]
    bins = bins_g0 + bins_t * (bins_g1 - bins_g0) # [N, t]

    return bins


def near_far_from_aabb(rays_o, rays_d, aabb, min_near=0.05):
    # rays: [N, 3], [N, 3]
    # bound: int, radius for ball or half-edge-length for cube
    # return near [N, 1], far [N, 1]

    # print("rays_o",rays_o.shape)
    # print("aabb",aabb.shape)


    tmin = ((aabb[0] - rays_o) / (rays_d + 1e-15)).detach() # [N, 3]
    tmax = ((aabb[1] - rays_o) / (rays_d + 1e-15)).detach()
    near = torch.where(tmin < tmax, tmin, tmax).amax(dim=-1, keepdim=True)
    far = torch.where(tmin > tmax, tmin, tmax).amin(dim=-1, keepdim=True)
    # if far < near, means no intersection, set both near and far to inf (1e9 here)
    mask = far < near
    near[mask] = 1e9
    far[mask] = 1e9
    # restrict near to a minimal value
    near = torch.clamp(near, min=min_near)

    return near, far

def batchify(fn, chunk=1024*64):
        """Constructs a version of 'fn' that applies to smaller batches.
        """
        if chunk is None:
            return fn
        def ret(inputs, inputs_dir=None):
            if inputs_dir is not None:
                return torch.cat([fn(inputs[i:i+chunk], inputs_dir[i:i+chunk]) for i in range(0, inputs.shape[0], chunk)], 0)
            return torch.cat([fn(inputs[i:i+chunk]) for i in range(0, inputs.shape[0], chunk)], 0)
        return ret

def get_masks(z_vals, target_d, truncation):
    '''
    Params:
        z_vals: torch.Tensor, (Bs, N_samples)
        target_d: torch.Tensor, (Bs,)
        truncation: float
    Return:
        front_mask: torch.Tensor, (Bs, N_samples)
        sdf_mask: torch.Tensor, (Bs, N_samples)
        fs_weight: float
        sdf_weight: float
    '''

    # before truncation
    front_mask = torch.where(z_vals < (target_d - truncation), torch.ones_like(z_vals), torch.zeros_like(z_vals))
    # after truncation
    back_mask = torch.where(z_vals > (target_d + truncation), torch.ones_like(z_vals), torch.zeros_like(z_vals))
    # valid mask
    depth_mask = torch.where(target_d > 0.0, torch.ones_like(target_d), torch.zeros_like(target_d))
    # Valid sdf regionn
    sdf_mask = (1.0 - front_mask) * (1.0 - back_mask) * depth_mask

    num_fs_samples = torch.count_nonzero(front_mask)
    num_sdf_samples = torch.count_nonzero(sdf_mask)
    num_samples = num_sdf_samples + num_fs_samples
    fs_weight = 1.0 - num_fs_samples / num_samples
    sdf_weight = 1.0 - num_sdf_samples / num_samples

    return front_mask, sdf_mask, fs_weight, sdf_weight


def compute_loss(prediction, target, loss_type='l2'):
    '''
    Params: 
        prediction: torch.Tensor, (Bs, N_samples)
        target: torch.Tensor, (Bs, N_samples)
        loss_type: str
    Return:
        loss: torch.Tensor, (1,)
    '''

    if loss_type == 'l2':
        return F.mse_loss(prediction, target)
    elif loss_type == 'l1':
        return F.smooth_l1_loss(prediction, target)

    raise Exception('Unsupported loss type')


def get_sdf_loss(z_vals, target_d, predicted_sdf, truncation, loss_type=None, grad=None):
    '''
    Params:
        z_vals: torch.Tensor, (Bs, N_samples)
        target_d: torch.Tensor, (Bs,)
        predicted_sdf: torch.Tensor, (Bs, N_samples)
        truncation: float
    Return:
        fs_loss: torch.Tensor, (1,)
        sdf_loss: torch.Tensor, (1,)
        eikonal_loss: torch.Tensor, (1,)
    '''
    front_mask, sdf_mask, fs_weight, sdf_weight = get_masks(z_vals, target_d, truncation)

    fs_loss = compute_loss(predicted_sdf * front_mask, torch.ones_like(predicted_sdf) * front_mask, loss_type) * fs_weight
    sdf_loss = compute_loss((z_vals + predicted_sdf * truncation) * sdf_mask, target_d * sdf_mask, loss_type) * sdf_weight

    if grad is not None:
        eikonal_loss = (((grad.norm(2, dim=-1) - 1) ** 2) * sdf_mask / sdf_mask.sum()).sum()
        return fs_loss, sdf_loss, eikonal_loss

    return fs_loss, sdf_loss

# def sdf_losses(sdf, z_vals, gt_depth,truncation, trunc_factor, depth_mask):
#         sdf = sdf[depth_mask]
#         z_vals = z_vals[depth_mask]
#         gt_depth = gt_depth[depth_mask]
#         front_mask = torch.where(z_vals < (gt_depth - truncation),
#                                  torch.ones_like(z_vals), torch.zeros_like(z_vals)).bool()
#         back_mask = torch.where(z_vals > (gt_depth + truncation),
#                                 torch.ones_like(z_vals), torch.zeros_like(z_vals)).bool()
#         center_mask = torch.where((z_vals > (gt_depth - trunc_factor * truncation)) *
#                                   (z_vals < (gt_depth + trunc_factor * truncation)),
#                                   torch.ones_like(z_vals), torch.zeros_like(z_vals)).bool()
#         tail_mask = (~front_mask) * (~back_mask) * (~center_mask)
#         fs_loss = F.mse_loss(sdf[front_mask], torch.ones_like(sdf[front_mask]))
#         center_loss = F.mse_loss((z_vals + sdf * truncation)[center_mask],
#                                  gt_depth.expand(z_vals.shape)[center_mask])
#         tail_loss = F.mse_loss((z_vals + sdf * truncation)[tail_mask],
#                                gt_depth.expand(z_vals.shape)[tail_mask])
#         return fs_loss, center_loss, tail_loss


def sdf_losses(sdf, z_vals, gt_depth, truncation, trunc_factor, depth_mask):
    sdf = sdf[depth_mask]
    z_vals = z_vals[depth_mask]
    gt_depth = gt_depth[depth_mask]

    if sdf.numel() == 0:
        zero = z_vals.new_tensor(0.0)
        return zero, zero, zero

    front_mask = z_vals < (gt_depth - truncation)
    back_mask = z_vals > (gt_depth + truncation)

    center_mask = (
        (z_vals > (gt_depth - trunc_factor * truncation)) &
        (z_vals < (gt_depth + trunc_factor * truncation))
    )

    tail_mask = (~front_mask) & (~back_mask) & (~center_mask)

    def masked_mse(pred, target, mask):
        if torch.any(mask):
            return F.mse_loss(pred[mask], target[mask])
        return pred.new_tensor(0.0)

    pred_depth = z_vals + sdf * truncation
    gt_depth_map = gt_depth.expand_as(z_vals)

    fs_loss = masked_mse(sdf, torch.ones_like(sdf), front_mask)
    center_loss = masked_mse(pred_depth, gt_depth_map, center_mask)
    tail_loss = masked_mse(pred_depth, gt_depth_map, tail_mask)

    return fs_loss, center_loss, tail_loss


# class InvertibleLaplaceDensity(nn.Module):
#     """
#     Implements forward mapping from sdf to density, and inverse mapping from density to sdf,
#     based on \n\sigma = \alpha * \Psi_\beta(-d) for Laplace CDF \Psi.
#     """
#     def __init__(self, beta_min=1e-4):
#         super().__init__()
#         # learnable raw beta parameter
#         self.beta_raw = nn.Parameter(torch.tensor(0.1))
#         self.beta_min = beta_min

#     def get_beta(self):
#         # ensure beta > 0
#         return torch.abs(self.beta_raw) + self.beta_min

#     def forward(self, sdf):
#         """
#         Forward: sdf -> density
#         density = alpha * Psi_beta(-sdf)
#         """
#         beta = self.get_beta()
#         alpha = 1.0 / beta
#         s = -sdf
#         # Laplace CDF
#         cdf = torch.where(
#             s <= 0,
#             0.5 * torch.exp(s / beta),
#             1 - 0.5 * torch.exp(-s / beta)
#         )
#         return alpha * cdf

#     def inverse(self, density):
#         """
#         Inverse: density -> sdf
#         Given density = alpha * u, where u = Psi_beta(-d).
#         Solve s = -d = Psi^{-1}(u), then d = -s.
#         """
#         beta = self.get_beta()
#         alpha = 1.0 / beta
#         u = density / alpha
#         # clamp for stability
#         u = torch.clamp(u, 1e-6, 1 - 1e-6)
#         # invert CDF
#         s = torch.where(
#             u <= 0.5,
#             beta * torch.log(2 * u),
#             -beta * torch.log(2 * (1 - u))
#         )
#         # sdf is -s
#         return -s



class InvertDensityToSDF(nn.Module):
    """
    Given a known density value σ(x), compute corresponding sdf(x),
    assuming σ(x) = α * Ψ_β(-sdf), with α = 1 / β and Ψ_β is Laplace CDF.
    """
    def __init__(self, beta_init=0.1, beta_min=1e-4):
        super().__init__()
        self.beta_raw = nn.Parameter(torch.tensor(beta_init))
        self.beta_min = beta_min

    def get_beta(self):
        # return torch.abs(self.beta_raw) + self.beta_min
        return F.softplus(self.beta_raw) + self.beta_min

    def density_to_sdf(self, density):
        """
        Invert the density value to recover sdf.
        σ = (1/β) * Ψ_β(-d) ⇒  d = -Ψ_β^{-1}(βσ)
        """

        beta = self.get_beta()
        alpha = 1.0 / beta
        u = density / alpha

        # Clamp to valid CDF range
        u = torch.clamp(u, 1e-6, 1 - 1e-6)

        # Invert Laplace CDF
        s = torch.where(
            u <= 0.5,
            beta * torch.log(2 * u),
            -beta * torch.log(2 * (1 - u))
        )

        # sdf = -s
        return -s


# Opacity approximation error bound functions

def compute_rectangle_bounds(d_vals, deltas, alpha, beta):
    """
    Compute per-interval bound B for opacity error using Theorem 2:
    B_T_beta = max_k exp(-R_hat(t_k)) * (exp(E_hat(t_{k+1})) - 1)

    d_vals: tensor of shape (n,) signed distances d_i at sample points
    deltas: tensor of shape (n-1,) interval widths
    alpha: scalar
    beta: scalar
    """
    # compute R_hat at t_k: cumulative sum of delta_i * sigma_i
    # density sigma_i = alpha * Psi_beta(-d_vals[i])  (using forward mapping)
    def psi(s):
        return torch.where(
            s <= 0,
            0.5 * torch.exp(s / beta),
            1 - 0.5 * torch.exp(-s / beta)
        )

    sigma_vals = alpha * psi(-d_vals)
    R_hat = torch.cat([
        torch.tensor([0.]),
        torch.cumsum(deltas * sigma_vals[:-1], dim=0)
    ])

    # approximate d_i^* by min(|d_i|, |d_{i+1}|)
    d_star = torch.min(d_vals[:-1].abs(), d_vals[1:].abs())
    # compute E_hat at t_{k+1}
    E_terms = (deltas ** 2) * torch.exp(-d_star / beta)
    E_hat = alpha / (4 * beta) * torch.cat([
        E_terms[:1],  # for first interval
        torch.cumsum(E_terms, dim=0)
    ])
    # compute B per interval
    B_intervals = torch.exp(-R_hat[:-1]) * (torch.exp(E_hat[1:]) - 1)
    # return max bound
    return torch.max(B_intervals)


def compute_ssim(img1, img2, metric):
    N = img1.shape[0]
    H = int(np.floor(np.sqrt(N)))
    W = N // H
    img1 = img1[:H*W].reshape(1, H, W, 3).permute(0, 3, 1, 2).contiguous()
    img2 = img2[:H*W].reshape(1, H, W, 3).permute(0, 3, 1, 2).contiguous()
    return metric(img1, img2)
# def compute_ssim(img1, img2):
#     # img1, img2: (N, 3), values in [0, 1]
#     N = img1.shape[0]
#     H = int(np.floor(np.sqrt(N)))
#     W = N // H
#     img1 = img1[:H*W].reshape(1, H, W, 3).permute(0, 3, 1, 2)  # -> (1, 3, H, W)
#     img2 = img2[:H*W].reshape(1, H, W, 3).permute(0, 3, 1, 2)
#     metric = StructuralSimilarityIndexMeasure(data_range=1.0)
#     return metric(img1, img2)


    

# 
# def compute_lpips(img1, img2, metric):
#     N = img1.shape[0]
#     H = int(np.floor(np.sqrt(N)))
#     W = N // H
#     img1 = img1[:H*W].reshape(1, H, W, 3).permute(0, 3, 1, 2).contiguous()
#     img2 = img2[:H*W].reshape(1, H, W, 3).permute(0, 3, 1, 2).contiguous()

#     img1 = img1 * 2 - 1
#     img2 = img2 * 2 - 1

#     return metric(img1, img2)

def _choose_mode(scale: float, want_edge: bool=False):
    """根据缩放倍率自动给出插值方式"""
    if scale == 1.0:
        return 'nearest'               # 只是“拼图”，不做插值
    if scale < 1.0:
        return 'area'                  # 下采样 → 区域平均
    # scale > 1
    return 'nearest' if want_edge else 'bicubic'

def _best_hw_factor_pair(N: int, H: int, W: int):
    """
    寻找 (h_c, w_c) 满足：
    - h_c * w_c == N
    - h_c | H, w_c | W
    - h_c / w_c ≈ H / W
    """
    best_pair = None
    min_ratio_diff = float('inf')
    target_ratio = H / W

    for h_c in range(1, H + 1):
        if N % h_c != 0:
            continue
        w_c = N // h_c
        if w_c > W or w_c == 0:
            continue
        if H % h_c != 0 or W % w_c != 0:
            continue
        ratio = h_c / w_c
        diff = abs(ratio - target_ratio)
        if diff < min_ratio_diff:
            min_ratio_diff = diff
            best_pair = (h_c, w_c)
    return best_pair


def _flat_to_resized(img_flat: torch.Tensor,
                     H: int,
                     W: int,
                     mode: str = 'bicubic') -> torch.Tensor:
    """
    img_flat : (N,3)          0~1 浮点
    H, W     : 目标全分辨率
    mode     : 'nearest'|'bilinear'|'bicubic'|'area' ...
    return   : (1,3,H,W)
    """
    N = img_flat.shape[0]
    if N == H * W:                       # ★ 已是满图
        return img_flat.reshape(H, W, 3).permute(2,0,1).unsqueeze(0)

     # 1. 自动寻找因子组合
    best = _best_hw_factor_pair(N, H, W)
    if best is None:
        # warnings.warn(
        #     f"[flat2resize] 无法匹配到与 H,W 兼容的采样网格，"
        #     f"将退回 sqrt 近似恢复（可能拉伸）"
        # )
        root = int(math.sqrt(N))
        while N % root != 0:
            root -= 1
        h_c, w_c = root, N // root
    else:
        h_c, w_c = best

    assert h_c * w_c == N, "内部逻辑错误，找出的 h_c*w_c ≠ N"

    # 2. 拼出低分辨率图像
    img_low = img_flat.reshape(h_c, w_c, 3).permute(2,0,1).unsqueeze(0)
    # device = img_low.device            # 记下原设备 (GPU)
    # img_cpu  = img_low.to("cpu")       # ① 拷到 CPU

    # # 3. 插值上采样
    # kwargs = {"align_corners": False} if mode in (
    #             "linear", "bilinear", "bicubic", "trilinear") else {}
    # mode = _choose_mode(1.0)
    # img_up = F.interpolate(img_cpu, size=(H, W), mode=mode, **({"align_corners": False} if mode in (
    #                       "linear","bilinear","bicubic","trilinear") else {}))
    # img_full = img_up.to(device)
    img_full = img_low
    return img_full


def compute_ssim(img1_flat: torch.Tensor,
                 img2_flat: torch.Tensor,
                 metric,
                 h: int,
                 w: int,
                 scale_factor: float = 1.0,
                 mode: str = 'bilinear',
                 min_side: int = 11):
    """
    img*_flat : (N,3)   (Torch float, 0-1)
    h, w      : 原始分辨率
    scale_factor : <1  = 下采样；>1 = 上采样；1 = 原大小
    mode      : 同 F.interpolate 的 mode
    """
    img1 = _flat_to_resized(img1_flat, h, w, mode)
    img2 = _flat_to_resized(img2_flat, h, w, mode)

    H0, W0 = img1.shape[-2:]
    if H0 < min_side or W0 < min_side:        # ★ 若太小就临时上采样
        target_hw = (max(H0, min_side), max(W0, min_side))
        kwargs = {"align_corners": False} if mode in (
                    "linear", "bilinear", "bicubic", "trilinear") else {}
        img1 = F.interpolate(img1, size=target_hw, mode='bilinear', **kwargs)
        img2 = F.interpolate(img2, size=target_hw, mode='bilinear', **kwargs)


    return metric(img1, img2)


def compute_lpips(img1_flat: torch.Tensor,
                  img2_flat: torch.Tensor,
                  metric,
                  h: int,
                  w: int,
                  mode: str = 'bilinear',
                  min_side: int = 64):
    """
    与 compute_ssim 同，但会把像素映射到 [-1,1] 后再算 LPIPS
    """
    img1 = _flat_to_resized(img1_flat, h, w, mode) * 2 - 1
    img2 = _flat_to_resized(img2_flat, h, w, mode) * 2 - 1

     # -------- NEW: 若网格太小，临时放大 -----------------
    H0, W0 = img1.shape[-2:]
    if H0 < min_side or W0 < min_side:
        target_hw = (max(H0, min_side), max(W0, min_side))
        kwargs = {"align_corners": False} if mode in (
                    "linear", "bilinear", "bicubic", "trilinear") else {}
        img1 = F.interpolate(img1, size=target_hw, mode='bilinear', **kwargs)
        img2 = F.interpolate(img2, size=target_hw, mode='bilinear', **kwargs)
    # ----------------------------------------------------

    return metric(img1, img2)


# def compute_lpips(img1, img2):
#     # img1, img2: (N, 3), values in [0, 1]
#     N = img1.shape[0]
#     H = int(np.floor(np.sqrt(N)))
#     W = N // H
#     img1 = img1[:H*W].reshape(1, H, W, 3).permute(0, 3, 1, 2)  # -> (1, 3, H, W)
#     img2 = img2[:H*W].reshape(1, H, W, 3).permute(0, 3, 1, 2)
#     img1 = img1 * 2 - 1
#     img2 = img2 * 2 - 1
#     metric = LearnedPerceptualImagePatchSimilarity(net_type='vgg')
#     return metric(img1, img2)


# def compute_ssim(img1, img2):
#     metric = StructuralSimilarityIndexMeasure(data_range=1.0)
#     return metric(img1, img2)


# def compute_lpips(img1, img2):
#     metric = LearnedPerceptualImagePatchSimilarity(net_type='vgg')
#     return metric(img1, img2)

def matrix_to_euler(R: torch.Tensor):
    """
    R : [..., 3, 3]  — 旋转矩阵
    return [..., 3]  — roll(x), pitch(y), yaw(z)  (rad)
    """
    # 注意：这里与之前 quat_to_euler 用的是同一套 Tait-Bryan XYZ 角
    sy = torch.sqrt(R[..., 0, 0]**2 + R[..., 1, 0]**2)
    singular = sy < 1e-6

    roll  = torch.atan2(R[..., 2, 1], R[..., 2, 2])
    pitch = torch.atan2(-R[..., 2, 0], sy)
    yaw   = torch.atan2(R[..., 1, 0], R[..., 0, 0])

    # 若发生奇异（pitch≈±90°），重新计算 roll
    roll  = torch.where(singular, torch.atan2(-R[..., 1, 2], R[..., 1, 1]), roll)
    return torch.stack([roll, pitch, yaw], dim=-1)     # [..., 3]

def pose_dist_matrix(T0: torch.Tensor, T1: torch.Tensor):
    """
    T? : [bs, 4, 4]  — 齐次位姿矩阵 (axis-angle + trans 已转换)
    返回   [bs]       — 距离标量，沿用 BundleFusion 加权：平移×1 + 旋转×2
    """
    # 1) 提取平移 (tx,ty,tz)
    t0, t1 = T0[..., :3, 3], T1[..., :3, 3]            # [bs, 3]

    # 2) 提取旋转并转欧拉
    R0, R1 = T0[..., :3, :3], T1[..., :3, :3]          # [bs, 3, 3]
    e0, e1 = matrix_to_euler(R0), matrix_to_euler(R1)  # [bs, 3]

    # 3) 计算距离（abs 差后做加权求和）
    dist_t = (t0 - t1).abs().sum(dim=-1)               # [bs]
    dist_r = (e0 - e1).abs().sum(dim=-1)               # [bs]
    dist   = 1.0 * dist_t + 2.0 * dist_r
    return dist


class _SafeExp(torch.autograd.Function):
    """
    与 JAX @custom_jvp safe_exp 等价：
        • 前向：y = exp(min(x, 88))
        • 反向：dy/dx = exp(min(x, 88))        (同 y 本身)
    这样既避免 exp(+Inf) 溢出，又保持梯度连贯。
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_clamped = torch.clamp_max(x, 88.0)
        y = torch.exp(x_clamped)
        ctx.save_for_backward(y)          # 反向只需 y
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (y,) = ctx.saved_tensors          # y = exp(min(x,88))
        return grad_output * y            # ∂y/∂x = y


def safe_exp(x: torch.Tensor) -> torch.Tensor:
    """torch.exp   but finite for x>88, with correct gradients."""
    return _SafeExp.apply(x)


# ------------------------ Density activation --------------------------
def density_activation(x: torch.Tensor) -> torch.Tensor:
    """
    与原论文/代码一致:  density = safe_exp(x - 1.0)
    """
    return safe_exp(x - 1.0)


def get_samples(n_samples, iw, ih, frames_width, frames_height, is_tracking):
    """Uniformly sample pixel coordinates for tracking or mapping."""
    if is_tracking:
        iW = int(iw)
        iH = int(ih)
        width = int(frames_width) - 2 * iW
        height = int(frames_height) - 2 * iH
    else:
        width = int(frames_width)
        height = int(frames_height)

    if width <= 0 or height <= 0:
        raise ValueError(f'Invalid sampling area: {width}x{height}')

    count = int(n_samples)
    if count < 0:
        raise ValueError(f'n_samples must be non-negative, got {count}')
    total = width * height
    if count <= total:
        indices = torch.randperm(total)[:count]
    else:
        indices = torch.randint(total, (count,))

    indices_h = torch.div(indices, width, rounding_mode='trunc')
    indices_w = indices % width
    return indices.long(), indices_w.long(), indices_h.long()
