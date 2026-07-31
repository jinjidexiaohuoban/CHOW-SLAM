import torch
import torch.nn as nn
import tinycudann as tcnn


class ColorNet(nn.Module):
    def __init__(
        self,
        config,
        out_ch=3,
        input_ch=4,
        geo_feat_dim=15,
        hidden_dim_color=64,
        num_layers_color=3,
        bias=True,
    ):
        super().__init__()
        self.input_ch = int(input_ch)
        self.geo_feat_dim = int(geo_feat_dim)
        self.out_ch = int(out_ch)
        self.hidden_dim_color = int(hidden_dim_color)
        self.num_layers_color = int(num_layers_color)
        self.model = self._build(config['decoder']['tcnn_network'], bias)

    def _build(self, use_tcnn, bias):
        if use_tcnn:
            return tcnn.Network(
                n_input_dims=self.input_ch + self.geo_feat_dim,
                n_output_dims=self.out_ch,
                network_config={
                    'otype': 'FullyFusedMLP',
                    'activation': 'ReLU',
                    'output_activation': 'None',
                    'n_neurons': self.hidden_dim_color,
                    'n_hidden_layers': self.num_layers_color - 1,
                },
            )

        layers = []
        for layer_idx in range(self.num_layers_color):
            in_dim = self.input_ch + self.geo_feat_dim if layer_idx == 0 else self.hidden_dim_color
            out_dim = self.out_ch if layer_idx == self.num_layers_color - 1 else self.hidden_dim_color
            layers.append(nn.Linear(in_dim, out_dim, bias=bias))
            if layer_idx != self.num_layers_color - 1:
                layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, input_feat):
        return self.model(input_feat)


class SDFNet(nn.Module):
    def __init__(self, config, input_ch=3, geo_feat_dim=15, hidden_dim=64, num_layers=2):
        super().__init__()
        self.input_ch = int(input_ch)
        self.geo_feat_dim = int(geo_feat_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.model = self._build(config['decoder']['tcnn_network'])

    def _build(self, use_tcnn):
        if use_tcnn:
            return tcnn.Network(
                n_input_dims=self.input_ch,
                n_output_dims=1 + self.geo_feat_dim,
                network_config={
                    'otype': 'FullyFusedMLP',
                    'activation': 'ReLU',
                    'output_activation': 'None',
                    'n_neurons': self.hidden_dim,
                    'n_hidden_layers': self.num_layers - 1,
                },
            )

        layers = []
        for layer_idx in range(self.num_layers):
            in_dim = self.input_ch if layer_idx == 0 else self.hidden_dim
            out_dim = 1 + self.geo_feat_dim if layer_idx == self.num_layers - 1 else self.hidden_dim
            layers.append(nn.Linear(in_dim, out_dim, bias=False))
            if layer_idx != self.num_layers - 1:
                layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, inputs, return_geo=True):
        output = self.model(inputs)
        return output if return_geo else output[..., :1]


class FeatureSDFNet_v2(nn.Module):
    """Unified CHOW-SLAM decoder for the active P-H representation.

    Geometry uses hybrid-hash features, explicit geometry features, and OneBlob
    positional features. Appearance/density uses explicit appearance features,
    positional features, and the geometry feature predicted by the SDF branch.
    """

    def __init__(
        self,
        config,
        input_ch=3,
        out_ch=8,
        input_ch_pos=12,
        geo_feat_dim=15,
        hidden_dim=32,
        num_layers=2,
        hidden_dim_color=32,
        num_layers_color=2,
        P_feat_ch=0,
        P_c_feat_ch=0,
    ):
        super().__init__()
        self.output_dim = int(config['decoder'].get('output_dim', out_ch))
        if self.output_dim != 8:
            raise ValueError('CHOW-SLAM uses the unified 8-channel decoder output.')

        self.input_ch = int(input_ch)
        self.input_ch_pos = int(input_ch_pos)
        self.geo_feat_dim = int(geo_feat_dim)
        # StyleSDF uses this learned sharpness when converting TSDF values to
        # ray-termination weights.
        self.beta = nn.Parameter(10.0 * torch.ones(1))
        self.p_geo_feat_ch = int(P_feat_ch or 0)
        self.p_color_feat_ch = int(P_c_feat_ch or 0)
        if (self.p_geo_feat_ch == 0) != (self.p_color_feat_ch == 0):
            raise ValueError('Geometry and appearance P features must be enabled together.')
        self.uses_p_features = self.p_geo_feat_ch > 0
        self.color_use_geo_feat = bool(config['decoder'].get('color_use_geo_feat', True))
        color_geo_feat_dim = self.geo_feat_dim if self.color_use_geo_feat else 0

        self.sdf_net = SDFNet(
            config,
            input_ch=self.input_ch + self.p_geo_feat_ch + self.input_ch_pos,
            geo_feat_dim=self.geo_feat_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        )
        self.color_net = ColorNet(
            config,
            input_ch=self.p_color_feat_ch + self.input_ch_pos,
            out_ch=self.output_dim,
            geo_feat_dim=color_geo_feat_dim,
            hidden_dim_color=hidden_dim_color,
            num_layers_color=num_layers_color,
        )

    def forward(
        self,
        embed,
        embed_pos,
        P_feat=None,
        P_c_feat=None,
    ):
        if self.uses_p_features and (P_feat is None or P_c_feat is None):
            raise ValueError('P-H decoding requires explicit multi-scale hybrid features.')

        sdf_inputs = [embed]
        if self.uses_p_features:
            sdf_inputs.append(P_feat)
        sdf_inputs.append(embed_pos)
        sdf_input = torch.cat(sdf_inputs, dim=-1)
        sdf_output = self.sdf_net(sdf_input, return_geo=True)
        sdf, geo_feat = sdf_output[..., :1], sdf_output[..., 1:]

        color_inputs = []
        if self.uses_p_features:
            color_inputs.append(P_c_feat)
        color_inputs.append(embed_pos)
        if self.color_use_geo_feat:
            color_inputs.append(geo_feat)
        appearance = self.color_net(torch.cat(color_inputs, dim=-1))

        # The first appearance channel is density, followed by diffuse/specular color features.
        output = torch.cat([sdf, appearance[..., :1], appearance[..., 1:]], dim=-1)
        return output, output
