cmake_minimum_required(VERSION 3.13)
project(rknn-yolo)

set(CMAKE_CXX_STANDARD_REQUIRED ON)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# rknn api
find_package(RknnAPI REQUIRED)
find_package(OpenCV 4.8.0 REQUIRED COMPONENTS core imgproc video highgui)

#rga
set(RGA_PATH ${CMAKE_SOURCE_DIR}/include/3rdparty/rga/RK3588)
set(RGA_LIB ${RGA_PATH}/lib/Linux//${LIB_ARCH}/librga.so)


add_executable(${PROJECT_NAME}
    src/postprocess.cc
    src/postprocess.h
    src/postprocess_ultralytics.cc
    src/postprocess_ultralytics.h
    src/rknn.h
    src/rknn.cpp
    src/main.cpp
)

target_include_directories(${PROJECT_NAME}
    PUBLIC include
    PUBLIC ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(${PROJECT_NAME}
    RknnAPI
    ${OpenCV_LIBS}
)