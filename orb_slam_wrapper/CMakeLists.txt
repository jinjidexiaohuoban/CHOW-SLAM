# This file is part of CHOW-SLAM.
# Copyright (C) 2026 Wenxuan Ji et al.
# Distributed under the GNU General Public License v3.0 or later.

cmake_minimum_required(VERSION 3.5)
project(orb_frontend_wrapper_full)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++14 -O3 -Wno-deprecated-declarations")

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# Find pybind11 from conda environment
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE pybind11_RESULT
)

if(pybind11_RESULT EQUAL 0)
    message(STATUS "Found pybind11 cmake dir: ${pybind11_DIR}")
    find_package(pybind11 CONFIG PATHS ${pybind11_DIR} REQUIRED)
else()
    message(FATAL_ERROR "pybind11 not found! Please install: pip install pybind11")
endif()

# Find OpenCV
find_package(OpenCV REQUIRED)

# Find Eigen3
find_package(Eigen3 3.1.0 REQUIRED)

# Find Pangolin
find_package(Pangolin REQUIRED)

# PCL is required by the bundled ORB-SLAM2 headless point-cloud integration.
find_package(PCL REQUIRED COMPONENTS common filters io)

# ORB-SLAM2路径
set(ORB_SLAM2_ROOT_DIR ${CMAKE_SOURCE_DIR}/../ORB_SLAM2)

# ORB-SLAM2 include directories
include_directories(
    ${ORB_SLAM2_ROOT_DIR}
    ${ORB_SLAM2_ROOT_DIR}/include
    ${ORB_SLAM2_ROOT_DIR}/Thirdparty/DBoW2
    ${ORB_SLAM2_ROOT_DIR}/Thirdparty/g2o
    ${OpenCV_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIR}
    ${Pangolin_INCLUDE_DIRS}
    ${Python3_INCLUDE_DIRS}
)

include_directories(${PCL_INCLUDE_DIRS})
add_definitions(${PCL_DEFINITIONS})
link_directories(${PCL_LIBRARY_DIRS})

# ORB-SLAM2 libraries
set(ORB_SLAM2_LIBS
    ${ORB_SLAM2_ROOT_DIR}/lib/libORB_SLAM2.so
    ${ORB_SLAM2_ROOT_DIR}/Thirdparty/DBoW2/lib/libDBoW2.so
    ${ORB_SLAM2_ROOT_DIR}/Thirdparty/g2o/lib/libg2o.so
)

# 检查ORB-SLAM2库是否存在
foreach(lib ${ORB_SLAM2_LIBS})
    if(NOT EXISTS ${lib})
        message(FATAL_ERROR "ORB-SLAM2 library not found: ${lib}\nPlease build ORB-SLAM2 first!")
    endif()
endforeach()

# 创建Python模块 - 使用完整System版本
pybind11_add_module(orb_frontend orb_frontend_full_system.cpp)

# 链接所有必要的库
target_link_libraries(orb_frontend PRIVATE
    ${ORB_SLAM2_LIBS}
    ${OpenCV_LIBS}
    ${EIGEN3_LIBS}
    ${Pangolin_LIBRARIES}
)

target_link_libraries(orb_frontend PRIVATE ${PCL_LIBRARIES})

# 设置输出目录
set_target_properties(orb_frontend PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}
)

message(STATUS "=== ORB-SLAM2 Frontend Wrapper Configuration ===")
message(STATUS "Python version: ${Python3_VERSION}")
message(STATUS "Python executable: ${Python3_EXECUTABLE}")
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "Eigen3 include: ${EIGEN3_INCLUDE_DIR}")
message(STATUS "Pangolin found: ${Pangolin_FOUND}")
message(STATUS "PCL version: ${PCL_VERSION}")
message(STATUS "ORB-SLAM2 root: ${ORB_SLAM2_ROOT_DIR}")
message(STATUS "ORB-SLAM2 libs: ${ORB_SLAM2_LIBS}")
message(STATUS "==============================================")
