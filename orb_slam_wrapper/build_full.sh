#!/bin/bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WRAPPER_DIR="$ROOT_DIR/orb_slam_wrapper"
BUILD_DIR="$WRAPPER_DIR/build_full"

echo "=========================================="
echo "Building ORB-SLAM2 Frontend Wrapper (Full)"
echo "=========================================="

# Require the bundled ORB-SLAM2 library.
ORB_SLAM2_LIB="$ROOT_DIR/ORB_SLAM2/lib/libORB_SLAM2.so"
if [ ! -f "$ORB_SLAM2_LIB" ]; then
    echo "❌ Error: ORB-SLAM2 library not found!"
    echo "   Expected: $ORB_SLAM2_LIB"
    echo ""
    echo "Please build ORB-SLAM2 first:"
    echo "  cd ../ORB_SLAM2"
    echo "  ./build.sh"
    exit 1
fi

echo "✅ ORB-SLAM2 library found: $ORB_SLAM2_LIB"

echo ""
echo "Creating build directory..."
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

echo ""
echo "Running CMake with the active Python environment..."
cmake -DCMAKE_BUILD_TYPE=Release ..

if [ $? -ne 0 ]; then
    echo "❌ CMake configuration failed!"
    exit 1
fi

# Build the Python module.
echo ""
echo "Compiling..."
make -j$(nproc)

if [ $? -ne 0 ]; then
    echo "❌ Compilation failed!"
    exit 1
fi

# CMake writes the module directly into the wrapper directory.
if compgen -G "$WRAPPER_DIR/orb_frontend*.so" > /dev/null; then
    echo "✅ Build successful!"
    echo ""
    echo "Module: $(ls "$WRAPPER_DIR"/orb_frontend*.so)"
    echo ""
    echo "You can now use it in Python:"
    echo "  from orb_slam_wrapper import orb_frontend"
    echo "  estimator = orb_frontend.ORBFrontendPoseEstimator(...)"
else
    echo "❌ Built module not found in wrapper directory"
    exit 1
fi

cd "$WRAPPER_DIR"
echo ""
echo "=========================================="
echo "Build completed successfully!"
echo "=========================================="
