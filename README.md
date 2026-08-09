# RKNN-YOLO

A lightweight **C++ implementation for running YOLO object detection models on Rockchip NPUs** using the RKNN Runtime.

The project is designed for edge AI applications on Rockchip platforms, especially **RK3588**.

## Features

* 🚀 Rockchip NPU acceleration using RKNN Runtime
* ⚡ Native C++ implementation
* 🧠 YOLO object detection
* 🔢 INT8 and floating-point outputs
* 📐 DFL bounding-box decoding
* 🎯 Confidence filtering and NMS
* 🖼️ OpenCV preprocessing
* 🎥 Video inference
* 🔌 NPU core selection

## Requirements

* Rockchip NPU device (tested on RK3588)
* Linux ARM64
* CMake
* C++ compiler
* OpenCV >= 4.8.0
* RKNN Runtime (`librknnrt.so` and `rknn_api.h`)

## Build

```bash
git clone https://github.com/ma-mehralian/rknn-yolo.git
cd rknn-yolo

mkdir build
cd build
cmake ..
make -j$(nproc)
```

If the RKNN Runtime is installed in a custom location:

```bash
cmake .. -DRKNN_API_DIR=/path/to/rknn_api
```

## Run

The repository includes an example YOLO11 INT8 model for RK3588 and a test video.

```bash
./rknn-yolo ../yolo11_i8_rk3588.rknn ../test.mp4
```

The processed video will be saved as:

```text
out.mp4
```

## Getting Started with RKNN on Rockchip

Before using this project, you need a Linux environment with the Rockchip NPU runtime installed.

If you are starting with a Rockchip board, this video shows how to install **Armbian Linux on Rockchip boards and prepare the environment for RKNN/NPU development**:

▶️ **[Installing Armbian Linux on Rockchip Boards for RKNN](https://www.youtube.com/watch?v=zSXOIaNyAq8)**
