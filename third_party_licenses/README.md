# Third-Party License Index

This directory indexes third-party components included in, or required to build,
CHOW-SLAM. It does not replace the original license text shipped with each
component.

| Component | License | License or source location |
| --- | --- | --- |
| ORB-SLAM2 | GPLv3 or later | `../ORB_SLAM2/License-gpl.txt`, `../ORB_SLAM2/LICENSE.txt` |
| DBoW2 | BSD 3-Clause | `../ORB_SLAM2/Thirdparty/DBoW2/LICENSE.txt` |
| g2o | BSD | `../ORB_SLAM2/Thirdparty/g2o/license-bsd.txt` |
| tiny-cuda-nn | BSD 3-Clause | External build dependency; see [upstream](https://github.com/NVlabs/tiny-cuda-nn) |
| tiny-cuda-nn bundled dependencies | See each component in the source checkout | `tiny-cuda-nn/dependencies/**/LICENSE*` after following the installation instructions |
| NumpyMarchingCubes | BSD 3-Clause declaration in its bundled package metadata | `../external/NumpyMarchingCubes/setup.py`; no standalone license text is included in this copied subtree |
| PCL | BSD 3-Clause | Build dependency; not redistributed as source here |
| Pangolin | MIT | Build dependency; see upstream project |
| OpenCV | BSD 3-Clause | Build/runtime dependency; see upstream project |
| Eigen3 | MPL-2.0 or LGPLv3, depending on version | Build dependency; see upstream project |

ORB-SLAM2's upstream dependency discussion is retained in
`../ORB_SLAM2/Dependencies.md`. For every dependency, comply with the exact
license text and version distributed or installed in your environment.

Before a public release, retain the attribution in
`external/NumpyMarchingCubes/setup.py` and verify the applicable upstream
license terms for that copied source tree. The metadata declaration above is
recorded for provenance; it is not a replacement for an upstream license file.
