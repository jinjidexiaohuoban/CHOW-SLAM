import torch
import torch.nn as nn
import torch.nn.functional as F
import tinycudann as tcnn
import numpy as np


def get_encoder(encoding, input_dim=3, 
                multires=6, # freq
                degree=4, # SH
                n_bins=16, #onebolb
                num_levels=16, level_dim=2, base_resolution=16, log2_hashmap_size=19, desired_resolution=2048, # hash/tiled grid
                align_corners=False, interpolation='linear', # grid
                **kwargs):

    if encoding == 'None':
        return lambda x, **kwargs: x, input_dim

    elif encoding == 'frequency_torch':
        encoder = FreqEncoder_torch(input_dim=input_dim, max_freq_log2=multires-1, N_freqs=multires, log_sampling=True)

    elif encoding == 'frequency':
        from freqencoder import FreqEncoder
        encoder = FreqEncoder(input_dim=input_dim, degree=multires)

    elif encoding == 'sh':
        from shencoder import SHEncoder
        encoder = SHEncoder(input_dim=input_dim, degree=degree)

    elif 'hash' in encoding.lower() in encoding.lower():
        # from gridencoder import GridEncoder
        # encoder = GridEncoder(input_dim=input_dim, num_levels=num_levels, level_dim=level_dim, base_resolution=base_resolution, log2_hashmap_size=log2_hashmap_size, desired_resolution=desired_resolution, gridtype='hash', align_corners=align_corners, interpolation=interpolation)
        # print("encoder",encoder.output_dim)

        per_level_scale = np.exp2(np.log2(desired_resolution  / base_resolution) / (num_levels - 1))
        encoder = tcnn.Encoding(
            n_input_dims=input_dim,
            encoding_config={
                "otype": 'HashGrid',
                "n_levels": num_levels,
                "n_features_per_level": level_dim,
                "log2_hashmap_size": log2_hashmap_size,
                "base_resolution": base_resolution,
                "per_level_scale": per_level_scale
            },
            dtype=torch.float
        )
        out_dim = encoder.n_output_dims

        print("encoder",out_dim)
        # print("encoder input",encoder.n_input_dims)

        return encoder, out_dim  
    
    # OneBlob encoding
    elif 'blob' in encoding.lower():
        encoder = tcnn.Encoding(
            n_input_dims=input_dim,
            encoding_config={
                "otype": "OneBlob",  # Component type.
                "n_bins": n_bins
            },
            dtype=torch.float
        )

        return encoder, encoder.n_output_dims
    
    elif 'tiled' in encoding.lower() in encoding.lower():
        from gridencoder import GridEncoder
        encoder = GridEncoder(input_dim=input_dim, num_levels=num_levels, level_dim=level_dim, base_resolution=base_resolution, log2_hashmap_size=log2_hashmap_size, desired_resolution=desired_resolution, gridtype='tiled', align_corners=align_corners, interpolation=interpolation)
    
    else:
        raise NotImplementedError('Unknown encoding mode, choose from [None, frequency, sh, hashgrid, tiledgrid]')

    return encoder, encoder.output_dim