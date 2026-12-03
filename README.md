# CHOW-SLAM: Compact Hybrid Representation with Complementary Overlap Window Optimization for RGB-D SLAM

CHOW-SLAM is an RGB-D neural SLAM system for dense reconstruction and online
camera tracking. It combines a compact hybrid scene representation,
overlap-window map optimization, and ORB-initialized two-stage neural tracking.

## Highlights

- **Compact hybrid representation.** The hash branch uses coarse hash planes
  and a fine 3D hash grid. The explicit branch uses a coarse 3D grid and fine
  tri-planes. A shared multi-output decoder predicts geometry, density, and
  appearance features.
- **Self-supervised ray-termination alignment.** A symmetric KL loss aligns
  TSDF-derived and density-derived ray-termination distributions.
- **Complementary overlap-window mapping.** Mapping jointly samples recent,
  high-overlap local, and historical keyframes, with loss-aware keyframe and
  bundle-adjustment scheduling.
- **Two-stage neural tracking.** ORB-SLAM2 provides a geometric RGB-D pose
  initialization that CHOW-SLAM refines through neural rendering alignment.


See [representation details](docs/REPRESENTATION.md) and
[overlap-window mapping](docs/OVERLAP_WINDOW.md) for implementation notes.

## Installation

Clone the repository and create a CUDA-enabled PyTorch environment compatible
with your GPU and CUDA toolkit. The code has been tested in a Python 3.9
environment named `chowslam`.

```bash
git clone https://github.com/jinjidexiaohuoban/CHOW-SLAM.git
cd CHOW-SLAM

conda create -n chowslam python=3.9
conda activate chowslam

# Install a CUDA-enabled PyTorch build matching the local CUDA version first.
# The tested environment uses PyTorch 2.6.0 with CUDA 12.4.
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt

python external/NumpyMarchingCubes/setup.py install
```

Build tiny-cuda-nn from source against the active PyTorch and CUDA toolchain:

```bash
git clone --recursive https://github.com/NVlabs/tiny-cuda-nn.git

# Optional compatibility fallback for older CUDA toolchains:
# git checkout 91ee479d275d322a65726435040fc20b56b9c991

cd tiny-cuda-nn/bindings/torch
python setup.py install
cd ../../..
```

The source checkout is ignored by Git and must not be committed to the
CHOW-SLAM repository.

Build the ORB-SLAM2 frontend used by the default two-stage tracker. Its PCL
point-cloud bookkeeping is headless; no PCL viewer window is launched.

```bash
cd ORB_SLAM2
./build.sh

cd ../orb_slam_wrapper
./build_full.sh
cd ..
```

ORB-SLAM2 requires OpenCV, Eigen3, Pangolin, and PCL. See
`ORB_SLAM2/Dependencies.md` for the upstream dependency notes.

## Dataset

Datasets are not distributed with this repository. Download and use each dataset
according to its original terms. Place them under `data/`, or pass
`--input_folder` to override the scene YAML's `data.datadir`.

### Replica

Download the Replica sequences released by the NICE-SLAM authors:

```bash
bash scripts/download_replica.sh
```

The expected layout is `data/Replica/<scene>/`, for example
`data/Replica/office0/`.

### ScanNet

Follow the official [ScanNet](http://www.scan-net.org/) download procedure.
Extract RGB and depth frames from each `.sens` file with the official
[SensReader](https://github.com/ScanNet/ScanNet/tree/master/SensReader/python)
tool, then place the scene under `data/ScanNet/scans/<scene>/`.

### TUM RGB-D

Download the three released TUM RGB-D sequences:

```bash
bash scripts/download_tum.sh
```

The expected layout is `data/TUM/rgbd_dataset_freiburg*/`.

## Run

Run CHOW-SLAM from the repository root:

```bash
conda activate chowslam
python chowslam.py --config configs/Replica/office0.yaml
```

Released configuration groups are:

```text
configs/Replica/  Replica rooms and offices
configs/ScanNet/  ScanNet scenes
configs/Tum/      TUM RGB-D sequences
```

To keep a scene YAML unchanged while using another data or output location:

```bash
python chowslam.py --config configs/Replica/office0.yaml \
  --input_folder /path/to/Replica/office0 \
  --output output/Replica/office0
```

## Evaluation

We employ a slightly different evaluation strategy to measure the quality of
the reconstruction; the code is available
[here](https://github.com/JingwenWang95/neural_slam_eval). If you want to
follow the NICE-SLAM evaluation protocol, please refer to its supplementary
material for detailed parameter settings.

CHOW-SLAM exports meshes for offline reconstruction evaluation with
`neural_slam_eval`. Mesh culling and reconstruction metrics are performed by
that external evaluator. For Replica, the evaluation uses ground-truth camera
poses, occlusion removal, and the scene's virtual cameras before computing
the 2D and 3D metrics; Depth L1 uses 1,000 evaluation views. Camera trajectory
evaluation remains in `tools/eval_ate.py`.

## Repository Layout

```text
model/                  Neural scene representation, decoder, and rendering
mp_slam/                Mapping, tracking, overlap selection, ORB integration
datasets/               RGB-D dataset readers
ORB_SLAM2/              Modified ORB-SLAM2 frontend and original notices
orb_slam_wrapper/       Python binding for the ORB-SLAM2 frontend
configs/                Replica, ScanNet, and TUM RGB-D configurations
third_party_licenses/   Third-party license index
```

## License

CHOW-SLAM is released under the GNU General Public License v3.0 or later; see
[LICENSE](LICENSE). The repository includes modified ORB-SLAM2 source code.
Its original notices and GPL terms are retained in `ORB_SLAM2/`, and the
file-specific integration notes are recorded in
`ORB_SLAM2/CHOW_SLAM_MODIFICATIONS.md`.

See [NOTICE.md](NOTICE.md) and
[third_party_licenses/README.md](third_party_licenses/README.md) for the
third-party notice index. This repository must not be relicensed as MIT, BSD,
or Apache-2.0 as a whole.

## Acknowledgments

CHOW-SLAM builds on ORB-SLAM2, NICE-SLAM, Neural RGB-D Surface Reconstruction,
Co-SLAM, tiny-cuda-nn, and the associated benchmark datasets. Please retain
their notices and cite the corresponding work when using those components.

## Citation

Please cite the CHOW-SLAM paper when it becomes available, together with the
relevant upstream work. For the RGB-D ORB frontend, cite:

```bibtex
@article{murORB2,
  title={{ORB-SLAM2}: an Open-Source {SLAM} System for Monocular, Stereo and {RGB-D} Cameras},
  author={Mur-Artal, Raul and Tardos, Juan D.},
  journal={IEEE Transactions on Robotics},
  volume={33},
  number={5},
  pages={1255--1262},
  year={2017}
}
```
