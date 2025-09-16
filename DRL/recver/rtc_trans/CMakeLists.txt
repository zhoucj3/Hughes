cmake_minimum_required(VERSION 3.5)
project(demo_yec_trans)

# 设置构建类型
set(CMAKE_BUILD_TYPE "Debug")
SET(CMAKE_CXX_FLAGS "-std=c++11 -Wno-deprecated-declarations")
add_compile_options(-fno-elide-constructors)

# 自动查找 FFmpeg 头文件路径（根据实际环境调整）
find_path(FFMPEG_INCLUDE_DIR libavformat/avformat.h
    PATHS /usr/include/x86_64-linux-gnu /usr/local/include
)
if (NOT FFMPEG_INCLUDE_DIR)
    message(FATAL_ERROR "Could not find libavformat/avformat.h, please install ffmpeg-dev or set correct path.")
endif()

# 添加头文件搜索路径
include_directories(${FFMPEG_INCLUDE_DIR})

# 查找 FFmpeg 库
find_library(AVFORMAT_LIB avformat)
find_library(AVCODEC_LIB avcodec)
find_library(AVUTIL_LIB avutil)
find_library(SWRESAMPLE_LIB swresample)
find_library(SWSCALE_LIB swscale)
find_library(AVFILTER_LIB avfilter)

# 导入库
add_executable(trans trans.cpp)

target_link_libraries(trans
    ${AVFORMAT_LIB}
    ${AVCODEC_LIB}
    ${AVUTIL_LIB}
    ${SWRESAMPLE_LIB}
    ${SWSCALE_LIB}
    ${AVFILTER_LIB}
)