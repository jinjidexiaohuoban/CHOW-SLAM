import torch
import torch.nn as nn

from activation import trunc_exp
from .merf_grid import MerfGrid
from .utils import InvertDensityToSDF, compute_loss, get_sdf_loss, mse2psnr, sample_pdf, sdf_losses


class JointEncoding(nn.Module):
    """CHOW-SLAM scene model using the compact P-H hybrid representation."""

    def __init__(self, config, bound_box):
        super().__init__()
        self.config = config
        self.bounding_box = bound_box
        self._set_resolution()

        grid_cfg = config['grid']
        self.merf_grid = MerfGrid(
            config=config,
            bound=self.bounding_box,
            grid_resolution=self.resolution_sdf,
            plane_resolution=self.resolution_sdf * 4,
            level_dim=2,
            num_levels=grid_cfg['num_levels'],
            log2_hashmap_size=grid_cfg['hash_size'],
            output_dim=config['decoder']['output_dim'],
            channels=8,
        )
        self.full_trans_model = InvertDensityToSDF()

        self.dataset = None
        self.current_frame_id = 0
        self.is_tracking = False
        self._is_tracking = False
        self._temp_skl_iter = None
        self._temp_skl_iters = None

        cam_cfg = config['cam']
        self.fx = cam_cfg['fx']
        self.fy = cam_cfg['fy']
        self.cx = cam_cfg['cx']
        self.cy = cam_cfg['cy']
        self.H = cam_cfg['H']
        self.W = cam_cfg['W']

    def _set_resolution(self):
        extent = (self.bounding_box[:, 1] - self.bounding_box[:, 0]).max()
        voxel_sdf = self.config['grid']['voxel_sdf']
        voxel_color = self.config['grid']['voxel_color']
        self.resolution_sdf = int(voxel_sdf if voxel_sdf > 10 else extent / voxel_sdf)
        self.resolution_color = int(voxel_color if voxel_color > 10 else extent / voxel_color)

    def _normalize_points(self, points):
        if not self.config['grid']['tcnn_encoding']:
            return points
        return (points - self.bounding_box[:, 0]) / (self.bounding_box[:, 1] - self.bounding_box[:, 0])

    def set_tracking_mode(self, is_tracking, frame_id):
        self.is_tracking = bool(is_tracking)
        self._is_tracking = bool(is_tracking)
        self.current_frame_id = int(frame_id)

    def set_dataset(self, dataset):
        self.dataset = dataset
        self.fx = dataset.fx
        self.fy = dataset.fy
        self.cx = dataset.cx
        self.cy = dataset.cy
        self.H = dataset.H
        self.W = dataset.W

    def get_scene_beta(self):
        return self.merf_grid.mlp.beta

    def query_sdfsdf(self, query_points, return_geo=False, embed=False, shading='full'):
        del shading
        if embed:
            hash_features, _ = self.merf_grid.continuous_field(query_points)
            if self.merf_grid.P_feature is not None:
                explicit_features = self.merf_grid.P_feature.build_geo_feature(query_points)
                return torch.cat([hash_features, explicit_features], dim=-1)
            return hash_features

        sdf = self.merf_grid(query_points, query=True)
        if not return_geo:
            return sdf
        geo_shape = (*query_points.shape[:-1], self.config['decoder']['geo_feat_dim'])
        return sdf, torch.zeros(geo_shape, device=query_points.device, dtype=query_points.dtype)

    def query_sdf(self, query_points, return_geo=False, embed=False):
        return self.query_sdfsdf(query_points, return_geo=return_geo, embed=embed)

    def _decode_normalized_points(self, points, query=False):
        if query:
            return {'sdf': self.merf_grid(points, query=True)}

        output, _ = self.merf_grid(points, query=False)
        sdf = output[..., 0]
        sigma = trunc_exp(output[..., 1] - 1.0)
        diffuse = torch.sigmoid(output[..., 2:5])
        specular = torch.cat([diffuse, torch.sigmoid(output[..., 5:])], dim=-1)
        return {
            'sdf': sdf,
            'sigma': sigma,
            'rsdf': self.full_trans_model.density_to_sdf(sigma),
            'diffuse': diffuse,
            'specular': specular,
        }

    def run_feature_network(
        self,
        inputs,
        d=None,
        shading='full',
        frame_id=None,
        curr_pose=None,
        curr_depth=None,
        query=False,
    ):
        del d, shading, frame_id, curr_pose, curr_depth
        return self._decode_normalized_points(self._normalize_points(inputs), query=query)

    def query_feature_color(self, query_points, shading='diffuse', fixed_viewdir=None, z_vals=None):
        del shading, fixed_viewdir, z_vals
        # extract_mesh converts mesh vertices to the normalized TCNN domain
        # before invoking this callback. Do not normalize them a second time.
        return self._decode_normalized_points(query_points)['diffuse']

    def query_color(self, query_points):
        return self.query_feature_color(query_points)

    def sdf2weights(self, sdf, z_vals, args=None):
        args = self.config if args is None else args
        truncation = args['training']['trunc']
        if args['training']['use_StyleSDF']:
            beta = self.get_scene_beta()
            alpha = 1.0 - torch.exp(-beta * torch.sigmoid(-sdf * beta))
            return alpha * torch.cumprod(
                torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10], dim=-1),
                dim=-1,
            )[..., :-1]

        weights = torch.sigmoid(sdf / truncation) * torch.sigmoid(-sdf / truncation)
        signs = sdf[:, 1:] * sdf[:, :-1]
        crossing = (signs < 0.0).to(sdf.dtype)
        first_crossing = torch.argmax(crossing, dim=1, keepdim=True)
        z_min = torch.gather(z_vals, 1, first_crossing)
        valid_region = z_vals < z_min + args['data']['sc_factor'] * truncation
        weights = weights * valid_region.to(weights.dtype)
        return weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)

    @staticmethod
    def sigma2weights(sigma, z_vals):
        sigma = torch.clamp(sigma, min=0.0)
        dists = z_vals[..., 1:] - z_vals[..., :-1]
        dists = torch.cat([dists, torch.full_like(dists[..., :1], 1e10)], dim=-1)
        alpha = 1.0 - torch.exp(-sigma * dists)
        return alpha * torch.cumprod(
            torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha[..., :-1] + 1e-10], dim=-1),
            dim=-1,
        )

    def symmetric_kl_weights(self, tsdf_weights, density_weights):
        eps = float(self.config['training'].get('skl_eps', 1e-8))
        tsdf_weights = torch.nan_to_num(torch.clamp(tsdf_weights, min=0.0))
        density_weights = torch.nan_to_num(torch.clamp(density_weights, min=0.0))
        num_samples = tsdf_weights.shape[-1]
        w = (tsdf_weights + eps) / (tsdf_weights.sum(dim=-1, keepdim=True) + eps * num_samples)
        w_hat = (density_weights + eps) / (density_weights.sum(dim=-1, keepdim=True) + eps * num_samples)
        return 0.5 * (
            w * (torch.log(w) - torch.log(w_hat))
            + w_hat * (torch.log(w_hat) - torch.log(w))
        ).sum(dim=-1).mean()

    def get_skl_lambda(self):
        training_cfg = self.config['training']
        if not training_cfg.get('use_skl_loss', False):
            return 0.0
        if self._is_tracking and not training_cfg.get('skl_apply_tracking', False):
            return 0.0

        initial_weight = float(training_cfg.get('skl_weight', 5e-4))
        if self._temp_skl_iter is None or self._temp_skl_iters is None:
            return initial_weight
        total_iters = max(1, int(self._temp_skl_iters))
        if total_iters == 1:
            return initial_weight
        progress = max(0.0, 1.0 - float(max(0, int(self._temp_skl_iter))) / float(total_iters - 1))
        return initial_weight * progress

    def sdfraw2outputs(self, raw, weights, z_vals, white_bkgd=False, shading='full'):
        del shading
        depth_map = torch.sum(weights * z_vals, dim=-1)
        depth_var = torch.sum(weights * torch.square(z_vals - depth_map.unsqueeze(-1)), dim=-1)
        acc_map = torch.sum(weights, dim=-1)
        disp_map = 1.0 / torch.maximum(
            torch.full_like(depth_map, 1e-10), depth_map / torch.clamp(acc_map, min=1e-10)
        )
        rgb_map = torch.sum(weights.unsqueeze(-1) * raw['diffuse'], dim=-2)
        specular_map = torch.sum(weights.unsqueeze(-1) * raw['specular'], dim=-2)
        if white_bkgd:
            rgb_map = rgb_map + (1.0 - acc_map[..., None])
        return rgb_map, disp_map, acc_map, depth_map, depth_var, specular_map

    def render_surface_color(self, points, normal):
        num_points = points.shape[0]
        trunc = self.config['training']['trunc']
        offsets = torch.linspace(-trunc, trunc, self.config['training']['n_range_d'], device=points.device)
        z_vals = offsets.unsqueeze(0).expand(num_points, -1)
        samples = points[:, None, :] + normal[:, None, :] * z_vals[..., None]
        raw = self.run_feature_network(samples)
        weights = self.sdf2weights(raw['sdf'], z_vals)
        rgb, _, _, _, _, _ = self.sdfraw2outputs(raw, weights, z_vals, self.config['training']['white_bkgd'])
        return rgb

    def _perturbation(self, z_vals):
        mids = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])
        upper = torch.cat([mids, z_vals[..., -1:]], dim=-1)
        lower = torch.cat([z_vals[..., :1], mids], dim=-1)
        return lower + (upper - lower) * torch.rand_like(z_vals)

    def surface_aware_sampling(self, rays_o, rays_d, target_d, truncation, perturb):
        sampling_cfg = self.config['sampling']
        n_stratified = int(sampling_cfg.get('n_stratified', 32))
        n_importance = int(sampling_cfg.get('n_importance', 8))
        near = float(self.config['cam']['near'])
        far = float(self.config['cam']['far'])
        device = rays_o.device
        num_rays = rays_o.shape[0]

        free_t = torch.linspace(0.0, 1.0, n_stratified, device=device)
        surface_t = torch.linspace(0.0, 1.0, n_importance, device=device)
        z_vals = torch.empty((num_rays, n_stratified + n_importance), device=device)
        depth = target_d.reshape(-1, 1)
        valid_depth = depth[:, 0] > 0

        if torch.any(valid_depth):
            valid = depth[valid_depth]
            free_samples = near + 1.2 * valid * free_t
            surface_samples = valid - 1.5 * truncation + 3.0 * truncation * surface_t
            sampled, _ = torch.sort(torch.cat([free_samples, surface_samples], dim=-1), dim=-1)
            z_vals[valid_depth] = self._perturbation(sampled) if perturb else sampled

        if torch.any(~valid_depth):
            rays_o_invalid = rays_o[~valid_depth].detach()
            rays_d_invalid = rays_d[~valid_depth].detach()
            with torch.no_grad():
                ray_origins = rays_o_invalid.unsqueeze(-1)
                ray_directions = rays_d_invalid.unsqueeze(-1)
                t = (self.bounding_box.unsqueeze(0).to(device) - ray_origins) / (ray_directions + 1e-10)
                far_box = torch.min(torch.max(t, dim=2)[0], dim=1)[0].unsqueeze(-1)
                far_box = torch.clamp(far_box + 0.01, min=near + 0.1, max=far)
                uniform = near * (1.0 - free_t) + far_box * free_t
                if perturb:
                    uniform = self._perturbation(uniform)

                invalid_points = rays_o_invalid[:, None, :] + rays_d_invalid[:, None, :] * uniform[..., None]
                normalized_points = self._normalize_points(invalid_points)
                sdf = self.query_sdfsdf(normalized_points)
                beta = self.get_scene_beta()
                alpha = 1.0 - torch.exp(-beta * torch.sigmoid(-sdf * beta))
                weights = alpha * torch.cumprod(
                    torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10], dim=-1),
                    dim=-1,
                )[..., :-1]
                importance = sample_pdf(uniform, weights[..., 1:-1], n_importance, det=False)
                sampled, _ = torch.sort(torch.cat([uniform, importance], dim=-1), dim=-1)
                z_vals[~valid_depth] = sampled

        return z_vals

    def _sample_depths(self, rays_o, rays_d, target_d, render):
        if render and self.config['data']['save_image']:
            sampling_cfg = self.config['render']
        else:
            sampling_cfg = self.config['training']

        n_range_d = int(sampling_cfg['n_range_d'])
        range_d = float(sampling_cfg['range_d'])
        n_samples_d = int(sampling_cfg['n_samples_d'])
        perturb = float(sampling_cfg['perturb'])
        near = float(self.config['cam']['near'])
        far = float(self.config['cam']['far'])
        num_rays = rays_o.shape[0]

        if target_d is not None and self.config['sampling'].get('use_surface_aware', True) and not render:
            return self.surface_aware_sampling(
                rays_o, rays_d, target_d, float(self.config['training']['truncation']), perturb
            )

        if target_d is not None:
            local = torch.linspace(-range_d, range_d, n_range_d, device=target_d.device)
            local = local.unsqueeze(0).expand(num_rays, -1) + target_d
            local[target_d.reshape(-1) <= 0] = torch.linspace(near, far, n_range_d, device=target_d.device)
            if n_samples_d > 0:
                uniform = torch.linspace(near, far, n_samples_d, device=rays_o.device).unsqueeze(0).expand(num_rays, -1)
                z_vals, _ = torch.sort(torch.cat([uniform, local], dim=-1), dim=-1)
            else:
                z_vals = local
        else:
            z_vals = torch.linspace(near, far, int(self.config['training']['n_samples']), device=rays_o.device)
            z_vals = z_vals.unsqueeze(0).expand(num_rays, -1)

        return self._perturbation(z_vals) if perturb > 0.0 else z_vals

    def render_sdfrays(self, rays_o, rays_d, target_d=None, shading='full', white_bkgd=False, render=False):
        z_vals = self._sample_depths(rays_o, rays_d, target_d, render)
        points = rays_o[:, None, :] + rays_d[:, None, :] * z_vals[..., None]
        if self.config['decoder'].get('contract', False):
            from .utils import contract
            points = contract(points)

        raw = self.run_feature_network(points, shading=shading, frame_id=self.current_frame_id)
        sdf = raw['sdf']
        weights = self.sdf2weights(sdf, z_vals)
        skl_lambda = self.get_skl_lambda()
        skl_loss = weights.new_zeros(())
        if self.training and skl_lambda > 0.0:
            skl_loss = self.symmetric_kl_weights(weights, self.sigma2weights(raw['sigma'], z_vals))

        rgb_map, disp_map, acc_map, depth_map, depth_var, specular_map = self.sdfraw2outputs(
            raw, weights, z_vals, white_bkgd, shading
        )

        if int(self.config['training']['n_importance']) > 0:
            rgb_map_0, disp_map_0, acc_map_0 = rgb_map, disp_map, acc_map
            depth_map_0, depth_var_0 = depth_map, depth_var
            z_mid = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])
            z_samples = sample_pdf(
                z_mid,
                weights[..., 1:-1],
                int(self.config['training']['n_importance']),
                det=float(self.config['training']['perturb']) == 0.0,
            ).detach()
            z_vals, _ = torch.sort(torch.cat([z_vals, z_samples], dim=-1), dim=-1)
            points = rays_o[:, None, :] + rays_d[:, None, :] * z_vals[..., None]
            if self.config['decoder'].get('contract', False):
                from .utils import contract
                points = contract(points)
            raw = self.run_feature_network(points, shading=shading, frame_id=self.current_frame_id)
            sdf = raw['sdf']
            weights = self.sdf2weights(sdf, z_vals)
            if self.training and skl_lambda > 0.0:
                skl_loss = self.symmetric_kl_weights(weights, self.sigma2weights(raw['sigma'], z_vals))
            rgb_map, disp_map, acc_map, depth_map, depth_var, specular_map = self.sdfraw2outputs(
                raw, weights, z_vals, white_bkgd, shading
            )

        result = {
            'rgb': rgb_map,
            'depth': depth_map,
            'disp_map': disp_map,
            'acc_map': acc_map,
            'depth_var': depth_var,
            'specular': specular_map,
            'sdf': sdf,
            'sigma': raw['sigma'],
            'skl_loss': skl_loss,
            'skl_lambda': skl_lambda,
            'weights': weights,
            'z_vals': z_vals,
            'raw': raw,
        }
        if int(self.config['training']['n_importance']) > 0:
            result.update({
                'rgb0': rgb_map_0,
                'disp0': disp_map_0,
                'acc0': acc_map_0,
                'depth0': depth_map_0,
                'depth_var0': depth_var_0,
                'z_std': torch.std(z_samples, dim=-1, unbiased=False),
            })
        return result

    def forward(
        self,
        rays_o,
        rays_d,
        target_rgb,
        target_d,
        global_step=0,
        curr_pose=None,
        curr_depth=None,
        frame_id=None,
        is_tracking=False,
        skl_iter=None,
        skl_iters=None,
    ):
        del global_step, curr_pose, curr_depth
        self._is_tracking = bool(is_tracking)
        self._temp_skl_iter = skl_iter
        self._temp_skl_iters = skl_iters
        if frame_id is not None:
            self.current_frame_id = int(frame_id)

        batch_rays_o, batch_rays_d = rays_o, rays_d
        batch_target_rgb, batch_target_d = target_rgb, target_d
        if not self.config['training']['raw']:
            with torch.no_grad():
                origin = rays_o.detach().unsqueeze(-1)
                direction = rays_d.detach().unsqueeze(-1)
                direction = torch.where(direction.abs() < 1e-8, torch.full_like(direction, 1e-8), direction)
                intersections = (self.bounding_box.unsqueeze(0).to(rays_o.device) - origin) / direction
                exit_depth = torch.min(torch.max(intersections, dim=2)[0], dim=1)[0]
                valid = (exit_depth >= target_d.reshape(-1)) & (target_d.reshape(-1) > 0)
                if not torch.any(valid):
                    valid = target_d.reshape(-1) > 0
            if torch.any(valid):
                batch_rays_o = rays_o[valid]
                batch_rays_d = rays_d[valid]
                batch_target_rgb = target_rgb[valid]
                batch_target_d = target_d[valid]

        render_dict = self.render_sdfrays(
            batch_rays_o,
            batch_rays_d,
            target_d=batch_target_d,
            white_bkgd=self.config['training']['white_bkgd'],
        )
        if not self.training:
            return render_dict

        if self.config['training']['raw']:
            valid_depth = (target_d.reshape(-1) > 0.0) & (target_d.reshape(-1) < self.config['cam']['depth_trunc'])
            rgb_weight = valid_depth[:, None].to(target_rgb.dtype)
            rgb_weight[rgb_weight == 0] = self.config['training']['rgb_missing']
            rgb_loss = compute_loss(render_dict['rgb'] * rgb_weight, target_rgb * rgb_weight)
            if torch.any(valid_depth):
                depth_loss = compute_loss(render_dict['depth'][valid_depth], target_d.reshape(-1)[valid_depth])
            else:
                depth_loss = render_dict['depth'].new_zeros(())
            psnr = mse2psnr(rgb_loss)
            psnr_full = mse2psnr(compute_loss(render_dict['rgb'], target_rgb))
            fs_loss, sdf_loss = get_sdf_loss(
                render_dict['z_vals'], target_d, render_dict['raw']['sdf'],
                self.config['training']['trunc'] * self.config['data']['sc_factor'], 'l2', grad=None,
            )
            center_loss = render_dict['depth'].new_zeros(())
            tail_loss = render_dict['depth'].new_zeros(())
        else:
            valid_depth = batch_target_d.reshape(-1) > 0.0
            rgb_loss = compute_loss(render_dict['rgb'], batch_target_rgb)
            if torch.any(valid_depth):
                depth_loss = torch.square(
                    batch_target_d.reshape(-1)[valid_depth] - render_dict['depth'].reshape(-1)[valid_depth]
                ).mean()
            else:
                depth_loss = render_dict['depth'].new_zeros(())
            psnr = mse2psnr(rgb_loss)
            psnr_full = psnr
            fs_loss, center_loss, tail_loss = sdf_losses(
                render_dict['raw']['sdf'],
                render_dict['z_vals'],
                batch_target_d,
                self.config['training']['truncation'],
                self.config['training']['trunc_factor'],
                valid_depth,
            )
            sdf_loss = render_dict['depth'].new_zeros(())

        rsdf_loss = compute_loss(render_dict['raw']['sdf'], render_dict['raw']['rsdf'], loss_type='l1')
        return {
            'rgb': render_dict['rgb'],
            'depth': render_dict['depth'],
            'rgb_loss': rgb_loss,
            'depth_loss': depth_loss,
            'sdf_loss': sdf_loss,
            'fs_loss': fs_loss,
            'center_loss': center_loss,
            'tail_loss': tail_loss,
            'rsdf_loss': rsdf_loss,
            'psnr': psnr,
            'psnr_full': psnr_full,
            'sdf': render_dict['sdf'],
            'sigma': render_dict['sigma'],
            'specular': render_dict['specular'],
            'weights': render_dict['weights'],
            'z_vals': render_dict['z_vals'],
            'skl_loss': render_dict['skl_loss'],
            'skl_lambda': render_dict['skl_lambda'],
        }

    def get_params(self, lr):
        mapping_lr = self.config['mapping'].get('lr', {})
        plane_lr = mapping_lr.get('planes_lr', lr * 5)
        color_plane_lr = mapping_lr.get('c_planes_lr', plane_lr)
        grid_lr = mapping_lr.get('grid_lr', plane_lr)
        color_grid_lr = mapping_lr.get('c_grid_lr', color_plane_lr)
        params = [
            {'params': self.full_trans_model.parameters(), 'lr': self.config['decoder']['beta_lr']},
            {'params': self.merf_grid.mlp.parameters(), 'weight_decay': 1e-6, 'lr': lr},
        ]

        for encoder, encoder_lr in (
            (self.merf_grid.grid_embed_fn, lr),
            (self.merf_grid.grid_embedpos_fn, lr),
            (self.merf_grid.plane_x_embed_fn, plane_lr),
            (self.merf_grid.plane_y_embed_fn, plane_lr),
            (self.merf_grid.plane_z_embed_fn, plane_lr),
        ):
            if encoder is not None:
                params.append({'params': encoder.parameters(), 'eps': 1e-15, 'lr': encoder_lr})

        explicit = self.merf_grid.P_feature
        if explicit is not None:
            for group, group_lr in (
                (explicit.active_geo_plane_parameters(), plane_lr),
                (explicit.active_color_plane_parameters(), color_plane_lr),
                (explicit.active_geo_grid_parameters(), grid_lr),
                (explicit.active_color_grid_parameters(), color_grid_lr),
            ):
                params.append({'params': group, 'lr': group_lr})
        return params
