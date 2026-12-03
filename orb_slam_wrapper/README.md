# ORB-SLAM2 Python Wrapper

CHOW-SLAM uses `orb_frontend_full_system.cpp` to wrap the bundled
ORB-SLAM2 `System` and its RGB-D tracking API. CMake builds the
`orb_frontend` module, which is loaded by `mp_slam/orb_pose_estimator.py`.

Build ORB-SLAM2 first (see the repository README), then run from the
CHOW-SLAM root with your Python environment activated:

```bash
python -m pip install pybind11
cd orb_slam_wrapper
./build_full.sh
python -c "import orb_frontend; print(orb_frontend.__file__)"
```

The build requires CMake, OpenCV, Eigen3, Pangolin, and PCL, and writes
`orb_frontend*.so` into this directory. The tracker uses the vocabulary,
camera settings, and pose mode specified in the dataset configuration.

License: GPL-3.0-or-later.
