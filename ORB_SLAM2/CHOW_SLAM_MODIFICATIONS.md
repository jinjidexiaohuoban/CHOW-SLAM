# CHOW-SLAM Modifications to ORB-SLAM2

This directory is derived from the official
[ORB-SLAM2](https://github.com/raulmur/ORB_SLAM2) release. The original README
is retained as `README_ORIGINAL.md`, and the original GPLv3 files remain in
this directory.

## Integration changes

- The RGB-D frontend exposes pose initialization, current pose access, and
  trajectory data required by CHOW-SLAM's neural tracking process.
- RGB-D frame and keyframe interfaces pass the data needed by the headless
  point-cloud bookkeeping path used during loop closure.
- `pointcloudmapping.{h,cc}` and `PointCloude.h` are CHOW-SLAM integration
  additions. They maintain point-cloud state without launching a PCL GUI.
- The system, tracking, local-mapping, loop-closing, map, frame, keyframe,
  optimizer, feature-extraction, and conversion interfaces contain targeted
  compatibility changes for the CHOW-SLAM frontend.
- The RGB-D example accepts an environment-controlled Pangolin viewer, while
  the CHOW-SLAM Python wrapper always requests headless operation.
- CMake settings add the PCL dependency required by the headless point-cloud
  bookkeeping implementation.

Every modified upstream `.cc` and `.h` file carries a CHOW-SLAM modification
notice after the original ORB-SLAM2 copyright block. New integration files
carry a corresponding GPLv3 notice at their file header.

## Modified upstream files

The following files retain their original ORB-SLAM2 notices and add a
CHOW-SLAM notice dated 2026-07-31:

| Subsystem | Modified files | CHOW-SLAM purpose |
| --- | --- | --- |
| System and pose bridge | `System.{h,cc}`, `Tracking.{h,cc}`, `Converter.{h,cc}`, `Examples/RGB-D/rgbd_tum.cc` | Expose RGB-D pose initialization, pose access, and neural-frontend integration. |
| RGB-D frame and map data | `Frame.{h,cc}`, `KeyFrame.{h,cc}`, `Map.{h,cc}`, `MapPoint.cc`, `KeyFrameDatabase.cc` | Carry the RGB-D and keyframe information used by the frontend and point-cloud bookkeeping. |
| Mapping and loop closure | `LocalMapping.{h,cc}`, `LoopClosing.{h,cc}`, `Optimizer.{h,cc}` | Keep neural-frontend state compatible with local mapping, BA, and loop-closure updates. |
| Feature matching and geometry | `ORBextractor.{h,cc}`, `ORBmatcher.cc`, `PnPsolver.{h,cc}`, `Sim3Solver.{h,cc}`, `Initializer.cc` | Adapt feature, correspondence, and geometric-estimation interfaces used by CHOW-SLAM. |
| Drawing and optional viewer plumbing | `FrameDrawer.cc`, `MapDrawer.cc`, `Viewer.{h,cc}` | Preserve ORB-SLAM2 compatibility while CHOW-SLAM requests headless operation. |

The CHOW-SLAM additions `pointcloudmapping.{h,cc}`, `PointCloude.h`, and
`thirdparty/flann_unordered_map_serialize_fix.h` carry their own GPLv3 source
notices. `CMakeLists.txt` and `orb_slam_wrapper/` are CHOW-SLAM build and
Python-binding integration files.

## Viewer behavior

The PCL `CloudViewer` thread has been removed from the CHOW-SLAM integration.
The Python ORB frontend constructs `ORB_SLAM2::System` with `bUseViewer=false`,
so normal CHOW-SLAM runs do not open a Pangolin or PCL viewer window.

## Attribution

ORB-SLAM2 copyright:

```text
Copyright (C) 2014-2016 Raul Mur-Artal, Jose M. M. Montiel and Juan D. Tardos
University of Zaragoza
```

CHOW-SLAM modifications:

```text
Copyright (C) 2026 Wenxuan Ji et al.
```
