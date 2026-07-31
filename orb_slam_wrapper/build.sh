#!/bin/bash

# 编译ORB-SLAM2前端Python绑定

echo "Building ORB Frontend Python Binding..."

# 创建build目录
mkdir -p build
cd build

# 运行cmake
cmake ..

# 编译
make -j$(nproc)

# 复制生成的.so文件到父目录
cp orb_frontend*.so ..

echo "Build completed! Module: orb_frontend"
echo "You can now import it in Python: import orb_frontend"
