"""Compact scene representation used by CHOW-SLAM.

Only two layouts are supported:
  1. P-H multi-scale hybrid: coarse hash planes + fine hash grid, augmented by
     an explicit coarse grid + fine tri-plane P branch.
  2. Hash-grid baseline: one 3D multi-resolution hash grid.
"""

import torch
import torch.nn as nn

from encoding import get_encoder

from .decoder import FeatureSDFNet_v2
from .explicit_grid_plane import ExplicitMSGridPlane


class MerfGrid(nn.Module):
    def __init__(
        self,
        config,
        bound,
        grid_resolution=512,
        plane_resolution=None,
        level_dim=2,
        num_levels=16,
        log2_hashmap_size=19,
        output_dim=8,
        channels=8,
    ):
        super().__init__()
        del plane_resolution, channels
        self.config = config
        self.bound = bound
        self.grid_resolution = int(grid_resolution)
        self.level_dim = int(level_dim)

        grid_cfg = config['grid']
        self.use_p_and_h = bool(grid_cfg.get('use_P_and_H', True))
        self.use_hybrid_hash_encoding = bool(grid_cfg.get('use_hybrid_hash_encoding', False))

        if self.use_p_and_h != self.use_hybrid_hash_encoding:
            raise ValueError(
                'CHOW-SLAM supports either P-H multi-scale hybrid '
                '(use_P_and_H=True and use_hybrid_hash_encoding=True) or '
                'the single 3D hash-grid baseline (both False).'
            )

        self.grid_embedpos_fn, self.grid_input_ch_pos = get_encoder(
            config['pos']['enc'], input_dim=3, n_bins=config['pos']['n_bins']
        )

        if self.use_p_and_h:
            self._init_hybrid_hash_encoders(grid_cfg, log2_hashmap_size, num_levels)
            self.P_feature = ExplicitMSGridPlane(config=config, bound=bound)
            self.P_feat_ch = 2 * self.P_feature.c_dim
            self.P_c_feat_ch = 2 * self.P_feature.c_dim
        else:
            self._init_grid_baseline(grid_cfg, log2_hashmap_size, num_levels)
            self.P_feature = None
            self.P_feat_ch = 0
            self.P_c_feat_ch = 0

        self.mlp = FeatureSDFNet_v2(
            config,
            input_ch=self.total_input_ch,
            out_ch=output_dim,
            input_ch_pos=self.grid_input_ch_pos,
            geo_feat_dim=config['decoder']['geo_feat_dim'],
            hidden_dim=config['decoder']['hidden_dim'],
            num_layers=config['decoder']['num_layers'],
            hidden_dim_color=config['decoder']['hidden_dim_color'],
            num_layers_color=config['decoder']['num_layers_color'],
            P_feat_ch=self.P_feat_ch,
            P_c_feat_ch=self.P_c_feat_ch,
        )

        layout = 'P-H multi-scale hybrid' if self.use_p_and_h else 'single 3D hash grid baseline'
        print(
            f'MerfGrid: {layout}; H features={self.total_input_ch}, '
            f'position features={self.grid_input_ch_pos}'
        )

    @staticmethod
    def _hybrid_level_resolution(level_idx, total_levels, base_resolution, top_resolution):
        if total_levels <= 1:
            return int(top_resolution)
        scale = (float(top_resolution) / float(base_resolution)) ** (1.0 / float(total_levels - 1))
        return max(1, int(round(float(base_resolution) * scale ** int(level_idx))))

    def _init_hybrid_hash_encoders(self, grid_cfg, log2_hashmap_size, fallback_levels):
        total_levels = int(grid_cfg.get('hybrid_hash_num_levels', fallback_levels))
        split_level = int(grid_cfg.get('hybrid_hash_split_level', total_levels // 2))
        if total_levels < 4 or not 1 <= split_level < total_levels:
            raise ValueError('Hybrid hash encoding needs at least four levels and a valid split level.')

        base_resolution = int(grid_cfg.get('hybrid_hash_base_resolution', 16))
        top_resolution = int(grid_cfg.get('hybrid_hash_top_resolution', self.grid_resolution))
        coarse_levels = split_level
        fine_levels = total_levels - split_level
        coarse_top = self._hybrid_level_resolution(
            coarse_levels - 1, total_levels, base_resolution, top_resolution
        )
        fine_base = self._hybrid_level_resolution(
            coarse_levels, total_levels, base_resolution, top_resolution
        )

        self.grid_embed_fn, self.grid_input_ch = get_encoder(
            grid_cfg['enc'],
            input_dim=3,
            level_dim=self.level_dim,
            num_levels=fine_levels,
            base_resolution=fine_base,
            log2_hashmap_size=log2_hashmap_size,
            desired_resolution=top_resolution,
        )
        self.plane_x_embed_fn, self.plane_x_input_ch = get_encoder(
            grid_cfg['enc'], input_dim=2, level_dim=self.level_dim,
            num_levels=coarse_levels, base_resolution=base_resolution,
            log2_hashmap_size=log2_hashmap_size, desired_resolution=coarse_top,
        )
        self.plane_y_embed_fn, self.plane_y_input_ch = get_encoder(
            grid_cfg['enc'], input_dim=2, level_dim=self.level_dim,
            num_levels=coarse_levels, base_resolution=base_resolution,
            log2_hashmap_size=log2_hashmap_size, desired_resolution=coarse_top,
        )
        self.plane_z_embed_fn, self.plane_z_input_ch = get_encoder(
            grid_cfg['enc'], input_dim=2, level_dim=self.level_dim,
            num_levels=coarse_levels, base_resolution=base_resolution,
            log2_hashmap_size=log2_hashmap_size, desired_resolution=coarse_top,
        )
        self.total_input_ch = (
            self.plane_x_input_ch
            + self.plane_y_input_ch
            + self.plane_z_input_ch
            + self.grid_input_ch
        )

    def _init_grid_baseline(self, grid_cfg, log2_hashmap_size, fallback_levels):
        levels = int(grid_cfg.get('grid_num_levels', fallback_levels))
        base_resolution = int(grid_cfg.get('hybrid_hash_base_resolution', 16))
        self.grid_embed_fn, self.grid_input_ch = get_encoder(
            grid_cfg['enc'],
            input_dim=3,
            level_dim=self.level_dim,
            num_levels=levels,
            base_resolution=base_resolution,
            log2_hashmap_size=log2_hashmap_size,
            desired_resolution=self.grid_resolution,
        )
        self.plane_x_embed_fn = None
        self.plane_y_embed_fn = None
        self.plane_z_embed_fn = None
        self.plane_x_input_ch = 0
        self.plane_y_input_ch = 0
        self.plane_z_input_ch = 0
        self.total_input_ch = self.grid_input_ch

    @staticmethod
    def _encode(encoder, xyz, input_dim, output_dim):
        values = encoder(xyz.reshape(-1, input_dim))
        return values.reshape(*xyz.shape[:-1], output_dim)

    def trilinear_interpolation(self, xyz):
        return (
            self._encode(self.grid_embed_fn, xyz, 3, self.grid_input_ch),
            self._encode(self.grid_embedpos_fn, xyz, 3, self.grid_input_ch_pos),
        )

    def bilinear_interpolation_x(self, xyz):
        yz = xyz[..., [1, 2]]
        return self._encode(self.plane_x_embed_fn, yz, 2, self.plane_x_input_ch)

    def bilinear_interpolation_y(self, xyz):
        xz = xyz[..., [0, 2]]
        return self._encode(self.plane_y_embed_fn, xz, 2, self.plane_y_input_ch)

    def bilinear_interpolation_z(self, xyz):
        xy = xyz[..., [0, 1]]
        return self._encode(self.plane_z_embed_fn, xy, 2, self.plane_z_input_ch)

    def continuous_field(self, xyz):
        grid_features, pos_features = self.trilinear_interpolation(xyz)
        if not self.use_p_and_h:
            return grid_features, pos_features

        features = torch.cat(
            [
                self.bilinear_interpolation_x(xyz),
                self.bilinear_interpolation_y(xyz),
                self.bilinear_interpolation_z(xyz),
                grid_features,
            ],
            dim=-1,
        )
        return features, pos_features

    def forward(self, xyz, query=False):
        hash_features, pos_features = self.continuous_field(xyz)
        p_geo = self.P_feature.build_geo_feature(xyz) if self.P_feature is not None else None
        if query:
            sdf_inputs = [hash_features]
            if p_geo is not None:
                sdf_inputs.append(p_geo)
            sdf_inputs.append(pos_features)
            return self.mlp.sdf_net(torch.cat(sdf_inputs, dim=-1), return_geo=False)

        p_color = self.P_feature.build_color_feature(xyz) if self.P_feature is not None else None
        return self.mlp(hash_features, pos_features, P_feat=p_geo, P_c_feat=p_color)

    def grad_total_variation(self, lambda_tv):
        for encoder in (
            self.grid_embed_fn,
            self.plane_x_embed_fn,
            self.plane_y_embed_fn,
            self.plane_z_embed_fn,
        ):
            if encoder is not None and hasattr(encoder, 'grad_total_variation'):
                encoder.grad_total_variation(lambda_tv)
