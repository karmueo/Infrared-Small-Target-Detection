# DNANet 红外小目标检测 - 完整部署教程

> 本教程详细介绍如何在本地环境部署 DNANet 红外小目标检测项目，包括环境配置、CUDA 推理加速、TensorRT 推理加速，以及如何处理你自己的红外视频。

## 目录

1. [项目简介](#1-项目简介)
2. [环境准备](#2-环境准备)
3. [Conda 环境配置](#3-conda-环境配置)
4. [PyTorch CUDA 配置与验证](#4-pytorch-cuda-配置与验证)
5. [原生 PyTorch 推理](#5-原生-pytorch-推理)
6. [CUDA 推理加速](#6-cuda-推理加速)
7. [TensorRT 推理加速](#7-tensorrt-推理加速)
8. [处理你自己的视频](#8-处理你自己的视频)
9. [常见问题与解决方案](#9-常见问题与解决方案)

---

## 1. 项目简介

**DNANet（Dense Nested Attention Network）** 是发表于 IEEE Transactions on Image Processing 的红外小目标检测网络。该项目提供了：

- 训练代码（`train.py`）
- 测试代码（`test.py`）
- 视频推理脚本（`infer_videos_binary.py`、`infer_videos_trt_progress.py`）
- 预训练模型权重

### 预训练模型

项目提供了三个数据集上预训练的 DNANet-ResNet-18 模型：

| 数据集 | mIoU | Pd | Fa |
|--------|------|----|----|
| NUDT-SIRST | 88.61% | 98.42% | 4.30×10⁻⁶ |
| NUAA-SIRST | 79.26% | 98.48% | 2.30×10⁻⁶ |
| NUST-SIRST | 46.73% | 81.29% | 33.87×10⁻⁶ |

---

## 2. 环境准备

### 2.1 硬件要求

- **GPU**：NVIDIA GPU（至少 4GB 显存，推荐 8GB+）
- **CUDA**：CUDA 11.1+（推荐 CUDA 11.8 或 12.x）
- **系统**：Linux (Ubuntu 18.04+) 或 Windows 10

### 2.2 软件要求

- Anaconda 或 Miniconda
- Python 3.8+
- NVIDIA Driver

### 2.3 拉取项目

```bash
# 克隆项目
git clone https://github.com/YimianDai/DNANet.git
cd DNANet

# 或者使用你本地的项目路径
cd /path/to/Infrared-Small-Target-Detection
```

---

## 3. Conda 环境配置

### 3.1 创建虚拟环境

```bash
# 创建 conda 环境
conda create -n dnanet python=3.10

# 激活环境
conda activate dnanet
```

### 3.2 安装 PyTorch (CUDA 版本)

```bash
# 安装 PyTorch (CUDA 11.8)
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

# 或者安装最新版本 (CUDA 12.x)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 3.3 安装项目依赖

```bash
# 安装基础依赖
pip install opencv-python scipy pillow matplotlib tqdm numpy

# 安装 scikit-image (用于连通分量分析)
pip install scikit-image
```

### 3.4 完整环境安装脚本

```bash
#!/bin/bash
# install_env.sh

# 创建环境
conda create -n dnanet python=3.10 -y
conda activate dnanet

# 安装 PyTorch (CUDA 11.8)
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

# 安装项目依赖
pip install opencv-python scipy pillow matplotlib tqdm numpy scikit-image

# 安装 tensorrt (如果需要 TensorRT 推理)
# 注意: 需要先下载 TensorRT Python 包
# pip install tensorrt

# 安装 torch2trt (如果需要 TensorRT 推理)
# pip install torch2trt

echo "环境安装完成！"
```

---

## 4. PyTorch CUDA 配置与验证

### 4.1 验证 CUDA 可用性

```bash
# 激活环境
conda activate dnanet

# 测试 CUDA 是否可用
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}'); print(f'GPU count: {torch.cuda.device_count()}'); print(f'GPU name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

### 4.2 预期输出

```
CUDA available: True
CUDA version: 11.8
GPU count: 1
GPU name: NVIDIA GeForce RTX 3090
```

### 4.3 下载预训练模型

项目提供了三个预训练模型，你需要下载至少一个：

| 模型文件 | 下载链接 |
|----------|----------|
| NUDT-SIRST_DNANet-ResNet-18.pth | [Google Drive](https://drive.google.com/file/d/1NDvjOiWecfWNPaO12KeIgiJMTKSFS6wj/view) |
| NUAA-SIRST_DNANet-ResNet-18.pth | [Google Drive](https://drive.google.com/file/d/1W0jFN9ZlaIdGFemYKi34tmJfGxjUGCRc/view) |
| NUST-SIRST_DNANet-ResNet-18.pth | [Google Drive](https://drive.google.com/file/d/1TF0bZRMsGuKzMhlHKH1LygScBveMcCS2/view) |

下载后将权重文件放入 `weights/` 目录：

```bash
# 创建 weights 目录
mkdir -p weights

# 移动下载的权重文件到 weights 目录
mv ~/Downloads/NUDT-SIRST_DNANet-ResNet-18.pth weights/
mv ~/Downloads/NUAA-SIRST_DNANet-ResNet-18.pth weights/
mv ~/Downloads/NUST-SIRST_DNANet-ResNet-18.pth weights/
```

---

## 5. 原生 PyTorch 推理

### 5.1 单张图片推理 (CPU)

```bash
# 使用 demo.py 进行单图推理
python demo.py \
  --img_demo_dir img_demo \
  --img_demo_index target1 \
  --suffix .png \
  --model DNANet \
  --backbone resnet_18 \
  --deep_supervision True \
  --st_model weights/NUDT-SIRST_DNANet-ResNet-18.pth \
  --base_size 256 \
  --crop_size 256 \
  --test_batch_size 1
```

### 5.2 视频批量推理 (CPU)

```bash
# 使用 infer_videos_binary.py 进行视频推理
python infer_videos_binary.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-binary-videos" \
  --weights weights/NUDT-SIRST_DNANet-ResNet-18.pth \
  --device cpu \
  --backend torch
```

### 5.3 命令行参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--input_dir` | 输入视频目录 | dataset/MY-DATA/红外目标片段 |
| `--output_dir` | 输出目录 | result/MY-DATA-binary-videos |
| `--weights` | 模型权重路径 | - |
| `--device` | 推理设备 (cpu/cuda/auto) | auto |
| `--backend` | 推理后端 (torch/trt) | torch |
| `--threshold` | 二值化阈值 | 0.0 |
| `--base_size` | 模型输入尺寸 | 256 |
| `--limit` | 仅处理前 N 个视频 (0=全部) | 0 |
| `--overwrite` | 覆盖已存在输出 | false |

---

## 6. CUDA 推理加速

### 6.1 使用 GPU 加速推理

只需要添加 `--device cuda` 参数即可使用 GPU 加速：

```bash
# CUDA 推理 (单模型)
python infer_videos_binary.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-binary-videos-cuda" \
  --weights weights/NUDT-SIRST_DNANet-ResNet-18.pth \
  --device cuda \
  --backend torch
```

### 6.2 CUDA 推理代码核心逻辑

```python
# infer_videos_binary.py 中的关键代码

import torch

# 1. 检查 CUDA 可用性
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 2. 加载模型到 GPU
model = load_model(weight_path, device)  # 模型已在 GPU 上

# 3. 推理时确保输入在 GPU 上
with torch.no_grad():
    for frame in frames:
        input_tensor = frame_to_tensor(frame, base_size, normalize).to(device)
        pred = model(input_tensor)  # GPU 推理
        # 后处理...
```

### 6.3 性能对比

| 推理方式 | FPS (RTX 3090) |
|----------|---------------|
| CPU (i9-10900K) | ~5-8 FPS |
| CUDA (RTX 3090) | ~80-120 FPS |

### 6.4 批量推理优化

可以通过调整 batch size 来进一步提升吞吐量：

```bash
# 批量推理 (batch_size > 1)
python infer_videos_binary.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-binary-videos-cuda" \
  --weights weights/NUDT-SIRST_DNANet-ResNet-18.pth \
  --device cuda \
  --backend torch
```

> 注意：当前实现主要针对实时视频流处理，batch size 默认为 1 以保持低延迟。

---

## 7. TensorRT 推理加速

### 7.1 TensorRT 简介

TensorRT 是 NVIDIA 的深度学习推理引擎，可以将模型优化为高度优化的 GPU kernel，显著提升推理速度。

### 7.2 安装 TensorRT

#### 方式一：pip 安装（推荐）

```bash
# 确定你的 CUDA 版本
python -c "import torch; print(torch.version.cuda)"

# 安装对应版本的 TensorRT
# CUDA 11.8
pip install tensorrt==8.6.1

# CUDA 12.x
pip install tensorrt
```

#### 方式二：从 NVIDIA 官网下载

1. 访问 [NVIDIA TensorRT Download](https://developer.nvidia.com/tensorrt-download)
2. 根据你的 CUDA 版本选择合适的 TensorRT 版本
3. 安装 Python 包：

```bash
# 解压下载的 TensorRT 包
cd TensorRT-8.6.1.6
pip install python/tensorrt-8.6.1-cp38-none-linux_x86_64.whl
pip install python/tensorrt_extra-8.6.1-cp38-none-linux_x86_64.whl
```

### 7.3 安装 torch2trt

```bash
# 安装 torch2trt
pip install torch2trt
```

### 7.4 验证 TensorRT 安装

```bash
# 测试 TensorRT
python -c "import tensorrt as trt; print(f'TensorRT version: {trt.__version__}')"

# 测试 torch2trt
python -c "import torch2trt; print('torch2trt installed successfully')"
```

### 7.5 TensorRT 推理命令

```bash
# TensorRT FP16 推理
python infer_videos_trt_progress.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-binary-videos-trt" \
  --weights weights/NUDT-SIRST_DNANet-ResNet-18.pth \
  --trt_fp16 \
  --print_every 25
```

### 7.6 多模型批量推理

```bash
# 使用三个模型进行推理
python infer_videos_trt_progress.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-binary-videos-trt" \
  --weights \
    weights/NUDT-SIRST_DNANet-ResNet-18.pth \
    weights/NUAA-SIRST_DNANet-ResNet-18.pth \
    weights/NUST-SIRST_DNANet-ResNet-18.pth \
  --trt_fp16 \
  --print_every 25
```

### 7.7 TensorRT 推理代码核心逻辑

```python
# infer_videos_binary.py 中的 TensorRT 相关代码

from torch2trt import TRTModule, torch2trt
import torch

def build_or_load_trt_model(wrapped_model, device, base_size, model_tag, cache_dir, fp16=False):
    """构建或加载 TensorRT 引擎"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    engine_name = f"{model_tag}_bs1_{base_size}_fp16{int(fp16)}.pth"
    engine_path = cache_dir / engine_name

    # 如果引擎已存在，直接加载
    if engine_path.exists():
        print(f"[INFO] Loading TRT engine cache: {engine_path}")
        trt_model = TRTModule()
        trt_model.load_state_dict(torch.load(str(engine_path), map_location=device))
        trt_model = trt_model.to(device).eval()
        return trt_model

    # 否则构建新的引擎
    print(f"[INFO] Building TRT engine: {engine_path}")
    dummy_input = torch.zeros((1, 3, base_size, base_size), device=device)

    with torch.no_grad():
        trt_model = torch2trt(
            wrapped_model,
            [dummy_input],
            fp16_mode=fp16,
            max_batch_size=1,
        )

    # 保存引擎以便复用
    torch.save(trt_model.state_dict(), str(engine_path))
    print(f"[INFO] TRT engine saved: {engine_path}")

    trt_model.eval()
    return trt_model
```

### 7.8 性能对比

| 推理方式 | FPS (RTX 3090) |
|----------|---------------|
| CPU (i9-10900K) | ~5-8 FPS |
| PyTorch CUDA | ~80-120 FPS |
| TensorRT FP16 | ~200-300 FPS |

### 7.9 TensorRT 引擎缓存

首次运行 TensorRT 推理时，会自动构建引擎并保存到 `weights/trt_engines/` 目录。后续运行时会自动加载缓存，无需重新构建。

```bash
# 查看缓存的引擎
ls -la weights/trt_engines/

# 删除缓存（强制重新构建）
rm -rf weights/trt_engines/*
```

---

## 8. 处理你自己的视频

### 8.1 准备视频文件

将你的红外视频放入一个目录：

```bash
# 创建视频目录
mkdir -p dataset/MY-DATA/红外目标片段

# 复制你的视频到该目录
# 支持格式: mp4, avi, mov, mkv
cp /path/to/your/video.mp4 dataset/MY-DATA/红外目标片段/
```

### 8.2 视频格式要求

- **支持格式**：MP4, AVI, MOV, MKV
- **分辨率**：任意（推理时会自动 resize 到 256×256）
- **帧率**：任意（输出视频会保持原帧率）

### 8.3 运行推理

```bash
# 处理你自己的视频
python infer_videos_binary.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-binary-videos" \
  --weights weights/NUDT-SIRST_DNANet-ResNet-18.pth \
  --device cuda \
  --backend torch
```

### 8.4 调整二值化阈值

不同的视频可能需要不同的阈值来获得最佳效果：

```bash
# 尝试不同的阈值
# 阈值越高，检测到的目标越少，但误检率越低
for threshold in 0.0 0.1 0.2 0.3 0.5; do
  python infer_videos_binary.py \
    --input_dir "dataset/MY-DATA/红外目标片段" \
    --output_dir "result/MY-DATA-binary-videos-th$threshold" \
    --weights weights/NUDT-SIRST_DNANet-ResNet-18.pth \
    --device cuda \
    --threshold $threshold
done
```

### 8.5 选择合适的模型

三个预训练模型适用于不同场景：

- **NUDT-SIRST**：合成数据集，适合通用场景
- **NUAA-SIRST**：真实红外图像，适合低噪声场景
- **NUST-SIRST**：复杂背景场景

```bash
# 可以用三个模型都跑一遍，对比效果
python infer_videos_trt_progress.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-binary-videos-all-models" \
  --weights \
    weights/NUDT-SIRST_DNANet-ResNet-18.pth \
    weights/NUAA-SIRST_DNANet-ResNet-18.pth \
    weights/NUST-SIRST_DNANet-ResNet-18.pth \
  --trt_fp16
```

### 8.6 输出结果

推理完成后，结果保存在指定目录：

```
result/MY-DATA-binary-videos/
└── NUDT-SIRST_DNANet-ResNet-18/
    ├── video1_binary.mp4   # 二值化结果 (0/255)
    └── video2_binary.mp4
```

---

## 9. 常见问题与解决方案

### 9.1 CUDA 不可用

**问题**：`RuntimeError: CUDA error: no CUDA-capable device is detected`

**解决**：
```bash
# 检查 NVIDIA 驱动
nvidia-smi

# 检查 PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"

# 如果返回 False，尝试重新安装 PyTorch CUDA 版本
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 9.2 TensorRT 导入失败

**问题**：`ModuleNotFoundError: No module named 'tensorrt'`

**解决**：
```bash
# 检查 CUDA 版本
nvcc --version

# 安装对应版本的 TensorRT
pip install tensorrt==8.6.1  # 根据你的 CUDA 版本选择
```

### 9.3 torch2trt 安装失败

**问题**：`ERROR: Could not find a version that satisfies the requirement torch2trt`

**解决**：
```bash
# 从源码安装
git clone https://github.com/NVIDIA-AI-IOT/torch2trt.git
cd torch2trt
pip install .
```

### 9.4 引擎缓存不兼容

**问题**：`TensorRT` 引擎加载失败或推理结果异常

**解决**：
```bash
# 删除旧的引擎缓存
rm -rf weights/trt_engines/*

# 重新运行推理，会自动重新构建引擎
python infer_videos_trt_progress.py --input_dir ... --weights ...
```

### 9.5 显存不足

**问题**：`RuntimeError: CUDA out of memory`

**解决**：
- 减少 batch size
- 使用 FP16 模式
- 释放不需要的变量：

```python
# 手动清理显存
del model
torch.cuda.empty_cache()
```

### 9.6 视频无法打开

**问题**：`cv2.VideoCapture` 返回 False

**解决**：
```bash
# 检查视频文件是否损坏
ffprobe your_video.mp4

# 安装 OpenCV 完整版
pip uninstall opencv-python -y
pip install opencv-python==4.8.1.78 opencv-contrib-python==4.8.1.78
```

### 9.7 推理速度慢

**优化建议**：

1. **使用 TensorRT FP16**：
```bash
python infer_videos_trt_progress.py --trt_fp16 ...
```

2. **使用更快的编解码器**：
修改 `cv2.VideoWriter_fourcc(*"mp4v")` 为 `"avc1"` 或 `"h264"`

3. **减少进度打印**：
```bash
python infer_videos_trt_progress.py --print_every 100
```

---

## 附录：完整命令参考

### 快速开始

```bash
# 1. 激活环境
conda activate dnanet

# 2. 使用 TensorRT 推理你的视频
python infer_videos_trt_progress.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/my-output" \
  --weights weights/NUDT-SIRST_DNANet-ResNet-18.pth \
  --trt_fp16
```

### 训练自己的模型

```bash
# 训练 DNANet
python train.py \
  --base_size 256 \
  --crop_size 256 \
  --epochs 1500 \
  --dataset NUDT-SIRST \
  --split_method 50_50 \
  --model DNANet \
  --backbone resnet_18 \
  --deep_supervision True \
  --train_batch_size 16 \
  --test_batch_size 16 \
  --mode TXT
```

---

> 如果本教程对你有帮助，欢迎在 CSDN 上点赞、收藏！如有问题，欢迎在评论区留言讨论。
