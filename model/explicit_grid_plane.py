"""Explicit multi-scale hybrid features used by the CHOW-SLAM P branch.

The branch has one intentional layout only:

    coarse feature = trilinearly interpolated 3D grid
    fine feature   = sum of three bilinearly interpolated feature planes
    output         = concat(coarse feature, fine feature)

Geometry and appearance use separate parameters.  Their coarse grid voxel
sizes and fine plane texel sizes come from ``planes_res`` and
``c_planes_res`` respectively.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExplicitMSGridPlane(nn.Module):
    """The explicit P branch of the compact multi-scale hybrid representation."""

    def __init__(self, config, bound):
        super().__init__()
        self.config = config
        self.bound = bound
        self.c_dim = int(config['model']['c_dim'])

        self.xyz_min = bound[:, 0]
        self.xyz_max = bound[:, 1]
        self.xyz_len = self.xyz_max - self.xyz_min

        geo_res = config.get('planes_res', {})
        color_res = config.get('c_planes_res', {})
        self.geo_grid_voxel = float(geo_res.get('coarse', 0.24))
        self.geo_plane_texel = float(geo_res.get('fine', 0.06))
        self.color_grid_voxel = float(color_res.get('coarse', 0.24))
        self.color_plane_texel = float(color_res.get('fine', 0.03))

        self.grid_c = self._make_grid(self.geo_grid_voxel)
        self.c_grid_c = self._make_grid(self.color_grid_voxel)
        self.plane_xy_f, self.plane_xz_f, self.plane_yz_f = self._make_planes(
            self.geo_plane_texel
        )
        self.c_plane_xy_f, self.c_plane_xz_f, self.c_plane_yz_f = self._make_planes(
            self.color_plane_texel
        )

        print(
            'Explicit multi-scale hybrid P branch: '
            f'geo grid={self.geo_grid_voxel:.3f}m, geo planes={self.geo_plane_texel:.3f}m, '
            f'color grid={self.color_grid_voxel:.3f}m, color planes={self.color_plane_texel:.3f}m'
        )

    def _axis_sizes(self, texel_size):
        extent = self.xyz_len.detach().cpu().tolist()
        return tuple(max(2, int(math.ceil(float(length) / texel_size))) for length in extent)

    def _make_grid(self, voxel_size):
        nx, ny, nz = self._axis_sizes(voxel_size)
        return nn.Parameter(torch.empty(1, self.c_dim, nz, ny, nx).normal_(mean=0.0, std=0.01))

    def _make_planes(self, texel_size):
        nx, ny, nz = self._axis_sizes(texel_size)
        xy = nn.Parameter(torch.empty(1, self.c_dim, ny, nx).normal_(mean=0.0, std=0.01))
        xz = nn.Parameter(torch.empty(1, self.c_dim, nz, nx).normal_(mean=0.0, std=0.01))
        yz = nn.Parameter(torch.empty(1, self.c_dim, nz, ny).normal_(mean=0.0, std=0.01))
        return xy, xz, yz

    @staticmethod
    def unit_to_grid_sample(xyz01):
        return xyz01 * 2.0 - 1.0

    def world_to_unit(self, xyz):
        xyz_min = self.xyz_min.to(xyz.device)
        xyz_len = self.xyz_len.to(xyz.device)
        return ((xyz - xyz_min) / (xyz_len + 1e-8)).clamp(0.0, 1.0)

    def _sample_grid(self, points, grid):
        count = points.shape[0]
        coords = points.reshape(1, 1, 1, count, 3)
        sampled = F.grid_sample(
            grid,
            coords,
            mode='bilinear',
            padding_mode='border',
            align_corners=True,
        )
        return sampled[0, :, 0, 0, :].transpose(0, 1)

    def _sample_planes(self, points, plane_xy, plane_xz, plane_yz):
        count = points.shape[0]

        def sample(plane, coords):
            values = F.grid_sample(
                plane,
                coords.reshape(1, 1, count, 2),
                mode='bilinear',
                padding_mode='border',
                align_corners=True,
            )
            return values[0, :, 0, :].transpose(0, 1)

        xy = sample(plane_xy, points[:, [0, 1]])
        xz = sample(plane_xz, points[:, [0, 2]])
        yz = sample(plane_yz, points[:, [1, 2]])
        return xy + xz + yz

    def _build_feature(self, xyz01, grid, planes):
        shape = xyz01.shape[:-1]
        points = self.unit_to_grid_sample(xyz01.reshape(-1, 3).clamp(0.0, 1.0))
        coarse = self._sample_grid(points, grid)
        fine = self._sample_planes(points, *planes)
        return torch.cat([coarse, fine], dim=-1).reshape(*shape, 2 * self.c_dim)

    def build_geo_feature(self, xyz01):
        return self._build_feature(
            xyz01,
            self.grid_c,
            (self.plane_xy_f, self.plane_xz_f, self.plane_yz_f),
        )

    def build_color_feature(self, xyz01):
        return self._build_feature(
            xyz01,
            self.c_grid_c,
            (self.c_plane_xy_f, self.c_plane_xz_f, self.c_plane_yz_f),
        )

    def build_multiscale_feature(self, xyz01):
        return self.build_geo_feature(xyz01)

    def active_geo_grid_parameters(self):
        return [self.grid_c]

    def active_color_grid_parameters(self):
        return [self.c_grid_c]

    def active_geo_plane_parameters(self):
        return [self.plane_xy_f, self.plane_xz_f, self.plane_yz_f]

    def active_color_plane_parameters(self):
        return [self.c_plane_xy_f, self.c_plane_xz_f, self.c_plane_yz_f]

    def tv_loss(self):
        value = self.grid_c.new_zeros(())
        for grid in self.active_geo_grid_parameters() + self.active_color_grid_parameters():
            value = value + torch.abs(grid[..., 1:] - grid[..., :-1]).mean()
            value = value + torch.abs(grid[:, :, :, 1:, :] - grid[:, :, :, :-1, :]).mean()
            value = value + torch.abs(grid[:, :, 1:, :, :] - grid[:, :, :-1, :, :]).mean()
        for plane in self.active_geo_plane_parameters() + self.active_color_plane_parameters():
            value = value + torch.abs(plane[..., 1:] - plane[..., :-1]).mean()
            value = value + torch.abs(plane[:, :, 1:, :] - plane[:, :, :-1, :]).mean()
        return value
