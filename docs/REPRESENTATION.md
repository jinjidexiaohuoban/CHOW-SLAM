# Compact Hybrid Representation

CHOW-SLAM uses two complementary feature branches for every query point
`x in R^3`. Both branches provide separate geometry and appearance features.

## H Branch: Hybrid Hash Encoding

The H branch has 16 multi-resolution levels split at level 8.

```text
levels 0..7   : three orthogonal 2D hash planes
levels 8..15  : one 3D hash grid
```

The three coarse planar encodings model large structures while reducing the
effect of a collision in a single plane. The fine 3D hash grid models
high-frequency local detail without tripling the high-resolution hash-table
budget. A OneBlob positional encoding is produced alongside the H features.

## P Branch: Explicit Multi-Scale Support

The P branch uses a fixed complementary multi-scale layout:

```text
coarse geometry/appearance: explicit 3D grid, 0.24 m voxels
fine geometry planes       : tri-planes, 0.06 m texels
fine appearance planes     : tri-planes, 0.03 m texels
```

For geometry, the branch produces

```text
F_P^g(x) = Concat(G_c^g(x), P_xy,f^g(x) + P_xz,f^g(x) + P_yz,f^g(x)).
```

Appearance uses the same layout with independent learnable parameters. This
provides structured local support without duplicating a dense fine 3D grid.

## Unified Decoder and SKL Supervision

The geometry head consumes H geometry features, P geometry features, and the
OneBlob position code. It predicts an SDF value and a 15-channel geometry
feature. The appearance head consumes the P appearance features, positional
features, and the geometry feature. It outputs four channels: one density
logit and three RGB logits (`decoder.output_dim: 4`). Concatenating the SDF
gives the five-channel output `[sdf, density, r, g, b]`. Density is activated
with `trunc_exp(logit - 1)` and RGB with sigmoid. TSDF-derived weights render
RGB and depth; density-derived weights supply the auxiliary SKL constraint.

Checkpoints from the previous eight-output appearance head have incompatible
final-layer shapes and cannot be loaded directly into this four-output head.

For samples along each ray, CHOW-SLAM derives one termination distribution from
the SDF and one from density. Their symmetric KL divergence is

```text
L_skl = 0.5 * sum_i [w_i log(w_i / w_hat_i)
                    + w_hat_i log(w_hat_i / w_i)].
```

`w_i` is the rendering distribution and `w_hat_i` is obtained from standard
volume-rendering weights computed from the density channel. The coefficient
starts at `5e-4` at the beginning of each tracking, first-mapping, or global-BA
loop and decays linearly to zero over that loop's iterations.
