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
10. [dev 分支代码改动说明](#10-dev-分支代码改动说明)

---

## 1. 项目简介

**DNANet（Dense Nested Attention Network）** 是发表于 IEEE Transactions on Image Processing 的红外小目标检测网络。该项目提供了：

- 训练代码（`train.py`）
- 测试代码（`test.py`）
- 视频推理脚本（`infer_videos_binary.py`、`infer_videos_trt_progress.py`）
- 预训练模型权重

### 预训练模型

项目提供了三个数据集上预训练的 DNANet-ResNet-18 模型：

| 数据集   | mIoU   | Pd     | Fa          |
|----------|--------|--------|-------------|
| NUDT-SIRST | 88.61% | 98.42% | 4.30×10⁻⁶  |
| NUAA-SIRST | 79.26% | 98.48% | 2.30×10⁻⁶  |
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

| 模型文件                             | 下载链接                                                     |
|--------------------------------------|--------------------------------------------------------------|
| NUDT-SIRST_DNANet-ResNet-18.pth     | [Google Drive](https://drive.google.com/file/d/1NDvjOiWecfWNPaO12KeIgiJMTKSFS6wj/view) |
| NUAA-SIRST_DNANet-ResNet-18.pth     | [Google Drive](https://drive.google.com/file/d/1W0jFN9ZlaIdGFemYKi34tmJfGxjUGCRc/view) |
| NUST-SIRST_DNANet-ResNet-18.pth     | [Google Drive](https://drive.google.com/file/d/1TF0bZRMsGuKzMhlHKH1LygScBveMcCS2/view) |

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

| 参数             | 说明                       | 默认值                          |
|------------------|----------------------------|---------------------------------|
| `--input_dir`    | 输入视频目录               | dataset/MY-DATA/红外目标片段   |
| `--output_dir`   | 输出目录                  | result/MY-DATA-binary-videos   |
| `--weights`      | 模型权重路径              | -                               |
| `--device`       | 推理设备 (cpu/cuda/auto) | auto                            |
| `--backend`      | 推理后端 (torch/trt)      | torch                          |
| `--threshold`    | 二值化阈值                | 0.0                            |
| `--base_size`    | 模型输入尺寸              | 256                            |
| `--limit`        | 仅处理前 N 个视频 (0=全部) | 0                              |
| `--overwrite`    | 覆盖已存在输出            | false                          |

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

| 推理方式       | FPS (RTX 3090) |
|----------------|-----------------|
| CPU (i9-10900K) | ~5-8 FPS       |
| CUDA (RTX 3090) | ~80-120 FPS   |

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

TensorRT 是 NVIDIA 的深度学习推理引擎，可以将 PyTorch/TensorFlow 模型优化为高度优化的 GPU kernel，显著提升推理速度。相比原生 PyTorch CUDA 推理，TensorRT 可以带来 2-3 倍的性能提升。

### 7.2 安装 TensorRT

#### 7.2.1 确认 CUDA 版本

在安装 TensorRT 之前，必须确认你的 CUDA 版本：

```bash
# 方法1: 通过 nvidia-smi 查看驱动支持的 CUDA 版本
nvidia-smi

# 方法2: 通过 PyTorch 查看运行时 CUDA 版本
python -c "import torch; print(f'CUDA version: {torch.version.cuda}')"

# 方法3: 通过 nvcc 查看编译器 CUDA 版本
nvcc --version
```

> **重要**：TensorRT 版本必须与 CUDA 版本匹配！

#### 7.2.2 CUDA 与 TensorRT 版本对应表

| CUDA 版本   | TensorRT 版本           | 推荐安装方式  |
|------------|------------------------|--------------|
| CUDA 11.8  | TensorRT 8.6.x        | pip / tar   |
| CUDA 12.x  | TensorRT 8.6.x / 10.x | pip / tar   |

#### 7.2.3 pip 安装（推荐）

```bash
# 激活环境
conda activate dnanet

# 根据你的 CUDA 版本选择合适的 TensorRT 版本

# CUDA 11.8
pip install tensorrt==8.6.1.post1

# CUDA 12.x
pip install tensorrt
```

#### 7.2.4 从 NVIDIA 官网下载安装

如果 pip 安装失败，建议从 NVIDIA 官网手动下载：

1. 访问 [NVIDIA TensorRT Download](https://developer.nvidia.com/tensorrt-download)
2. 登录 NVIDIA 开发者账号
3. 根据你的 CUDA 版本选择合适的 TensorRT 版本
4. 下载 TensorRT xxx Linux x86_64 CUDA xxx tar.gz

```bash
# 解压下载的 TensorRT 包
tar -xzf TensorRT-8.6.1.6.Linux.x86_64.cuda-11.8.tar.gz
cd TensorRT-8.6.1.6

# 安装 Python 包
pip install python/tensorrt-8.6.1-cp38-none-linux_x86_64.whl
pip install python/tensorrt_extra-8.6.1-cp38-none-linux_x86_64.whl
pip install python/uff-0.6.9-py2.py3-none-any.whl
pip install python/onnx_graphsurgeon-0.3.12-py2.py3-none-any.whl

# 设置环境变量（可选，写入 ~/.bashrc）
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/path/to/TensorRT-8.6.1.6/lib
```

#### 7.2.5 验证 TensorRT 安装

```bash
# 测试 TensorRT 基础功能
python -c "import tensorrt as trt; print(f'TensorRT version: {trt.__version__}')"

# 测试 TensorRT Builder
python -c "
import tensorrt as trt
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
print('TensorRT Builder OK:', builder is not None)
"
```

### 7.3 安装 torch2trt

torch2trt 是 PyTorch 到 TensorRT 的转换工具，可以自动将 PyTorch 模型转换为 TensorRT 引擎。

#### 7.3.1 pip 安装

```bash
pip install torch2trt
```

#### 7.3.2 源码安装（推荐）

```bash
# 克隆仓库
git clone https://github.com/NVIDIA-AI-IOT/torch2trt.git
cd torch2trt

# 安装
pip install .

# 或者安装时指定路径
python setup.py develop
```

#### 7.3.3 验证 torch2trt 安装

```bash
# 测试 torch2trt
python -c "import torch2trt; print('torch2trt installed successfully')"

# 测试完整的转换流程
python -c "
import torch
import torch2trt

# 创建简单模型测试
model = torch.nn.Linear(10, 10)
x = torch.randn(1, 10).cuda()

# 转换为 TensorRT
model = model.cuda()
model_trt = torch2trt(model, [x])

print('torch2trt conversion OK:', model_trt is not None)
"
```

### 7.4 改造原有代码支持 TensorRT 推理

如果你想在自己的项目中添加 TensorRT 支持，可以按照以下步骤改造代码。

#### 7.4.1 核心改造步骤

**Step 1: 添加 TensorRT 转换函数**

```python
# trt_utils.py

import torch
from torch2trt import TRTModule, torch2trt
from pathlib import Path

def build_or_load_trt_model(
    wrapped_model: torch.nn.Module,
    device: torch.device,
    input_shape: tuple = (1, 3, 256, 256),
    model_tag: str = "model",
    cache_dir: str = "trt_engines",
    fp16: bool = True
) -> TRTModule:
    """
    构建或加载 TensorRT 引擎

    Args:
        wrapped_model: 包装后的 PyTorch 模型
        device: 推理设备
        input_shape: 输入张量形状 (batch, channels, height, width)
        model_tag: 模型标识符，用于缓存命名
        cache_dir: 引擎缓存目录
        fp16: 是否使用 FP16 精度

    Returns:
        TensorRT 模型
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    # 引擎文件名
    engine_name = f"{model_tag}_bs{input_shape[0]}_fp16{int(fp16)}.engine"
    engine_path = cache_path / engine_name

    # 如果引擎已存在，直接加载
    if engine_path.exists():
        print(f"[TRT] Loading engine from: {engine_path}")
        trt_model = TRTModule()
        trt_model.load_state_dict(
            torch.load(str(engine_path), map_location=device, weights_only=False)
        )
        trt_model = trt_model.to(device).eval()
        return trt_model

    # 构建新引擎
    print(f"[TRT] Building engine: {engine_path}")
    dummy_input = torch.zeros(input_shape, device=device)

    with torch.no_grad():
        trt_model = torch2trt(
            wrapped_model,
            [dummy_input],
            fp16_mode=fp16,
            max_batch_size=input_shape[0],
            opt_shapes=[(dummy_input, (1, 3, 256, 256))],  # 优化动态形状
        )

    # 保存引擎
    torch.save(trt_model.state_dict(), str(engine_path))
    print(f"[TRT] Engine saved to: {engine_path}")

    trt_model.eval()
    return trt_model
```

**Step 2: 包装模型**

```python
# model_wrapper.py

import torch
import torch.nn as nn

class InferenceWrapper(nn.Module):
    """推理包装器，处理模型输出"""
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        # 处理多输出情况（如深度监督）
        if isinstance(out, (list, tuple)):
            out = out[-1]
        return out

def prepare_model_for_trt(model: nn.Module, device: torch.device) -> nn.Module:
    """准备模型用于 TensorRT 转换"""
    model = model.to(device).eval()
    wrapper = InferenceWrapper(model)
    return wrapper
```

**Step 3: 集成到推理流程**

```python
# infer_trt.py

import argparse
import cv2
import torch
from torchvision import transforms

from your_model import YourModel, load_model
from trt_utils import build_or_load_trt_model
from model_wrapper import prepare_model_for_trt

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--use_trt", action="store_true", help="使用 TensorRT 推理")
    parser.add_argument("--fp16", action="store_true", help="使用 FP16 精度")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()

def frame_to_tensor(frame, size=256):
    """BGR 帧转换为模型输入张量"""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, (size, size))
    tensor = torch.from_numpy(frame_resized).permute(2, 0, 1).float() / 255.0

    # ImageNet 归一化
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tensor = normalize(tensor)
    return tensor.unsqueeze(0)

def infer_video(model, video_path, output_path, device, size=256, threshold=0.0):
    """推理单个视频"""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 创建输出视频
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height), isColor=False)

    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # 转换为张量并推理
            inp = frame_to_tensor(frame, size).to(device)
            pred = model(inp)

            # 后处理：二值化
            mask = (pred.squeeze().cpu().numpy() > threshold).astype('uint8') * 255
            mask = cv2.resize(mask, (width, height))
            writer.write(mask)

    cap.release()
    writer.release()

def main():
    args = parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # 加载模型
    base_model = load_model(args.weights, device)

    if args.use_trt:
        # 准备 TensorRT
        wrapped_model = prepare_model_for_trt(base_model, device)
        model = build_or_load_trt_model(
            wrapped_model,
            device,
            input_shape=(1, 3, 256, 256),
            model_tag="dnanet",
            fp16=args.fp16
        )
    else:
        model = base_model

    # 遍历视频目录进行推理
    # ... (省略目录遍历代码)

if __name__ == "__main__":
    main()
```

#### 7.4.2 改造原 test.py 支持 TensorRT

如果你想让原始的 `test.py` 支持 TensorRT 推理，可以按以下方式改造：

```python
# test_trt.py (在 test.py 基础上改造)

import argparse
import torch
from model.model_DNANet import DNANet, Res_CBAM_block
from model.load_param_data import load_param
from torch2trt import torch2trt

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--st_model", type=str, required=True)
    parser.add_argument("--use_trt", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    # ... 其他参数
    return parser.parse_args()

def load_model(weight_path, device):
    """加载模型"""
    nb_filter, num_blocks = load_param("three", "resnet_18")
    model = DNANet(
        num_classes=1,
        input_channels=3,
        block=Res_CBAM_block,
        num_blocks=num_blocks,
        nb_filter=nb_filter,
        deep_supervision="True",
    )
    ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    return model.to(device).eval()

def convert_to_trt(model, device, fp16=True):
    """转换为 TensorRT"""
    dummy_input = torch.zeros((1, 3, 256, 256), device=device)
    with torch.no_grad():
        trt_model = torch2trt(
            model,
            [dummy_input],
            fp16_mode=fp16,
            max_batch_size=1,
        )
    return trt_model

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载模型
    model = load_model(args.st_model, device)

    # 可选：转换为 TensorRT
    if args.use_trt:
        print("Converting to TensorRT...")
        model = convert_to_trt(model, device, args.fp16)
        print("TensorRT conversion done!")

    # 后续推理逻辑与原 test.py 相同...
    # ...

if __name__ == "__main__":
    main()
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

| 推理方式         | FPS (RTX 3090) |
|------------------|-----------------|
| CPU (i9-10900K)  | ~5-8 FPS       |
| PyTorch CUDA     | ~80-120 FPS   |
| TensorRT FP16    | ~200-300 FPS  |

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

### 8.3 快速开始：使用现有脚本推理

项目提供了两个现成的推理脚本，你可以直接使用：

#### 方式一：PyTorch 方式 CUDA 推理

```bash
# 确保 CUDA 可用
python -c "import torch; print(torch.cuda.is_available())"

# 运行推理
python infer_videos_binary.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-binary-videos" \
  --weights weights/NUDT-SIRST_DNANet-ResNet-18.pth \
  --device cuda \
  --backend torch
```

#### 方式二：TensorRT 推理（推荐）

```bash
# 确保 TensorRT 已安装
python -c "import tensorrt; print('TensorRT OK')"

# 运行推理
python infer_videos_trt_progress.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-binary-videos-trt" \
  --weights weights/NUDT-SIRST_DNANet-ResNet-18.pth \
  --trt_fp16
```

### 8.4 高级功能（dev 分支新增）

dev 分支在官方代码基础上新增了多个实用功能：

#### 8.4.1 四分屏输出模式 (quad)

使用三个模型同时推理，输出四分屏视频：
- 左上：原始红外视频
- 右上：NUDT-SIRST 模型检测结果
- 左下：NUAA-SIRST 模型检测结果
- 右下：NUST-SIRST 模型检测结果

```bash
python infer_videos_trt_progress.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-quad-trt" \
  --weights \
    weights/NUDT-SIRST_DNANet-ResNet-18.pth \
    weights/NUAA-SIRST_DNANet-ResNet-18.pth \
    weights/NUST-SIRST_DNANet-ResNet-18.pth \
  --output_mode quad \
  --trt_fp16 \
  --overwrite
```

#### 8.4.2 ROI 区域屏蔽

可以屏蔽视频中不需要检测的区域（如字幕、UI 干扰等）：

```bash
# 屏蔽左上角区域 (x1,y1,x2,y2)
python infer_videos_trt_progress.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-quad-trt" \
  --weights \
    weights/NUDT-SIRST_DNANet-ResNet-18.pth \
    weights/NUAA-SIRST_DNANet-ResNet-18.pth \
    weights/NUST-SIRST_DNANet-ResNet-18.pth \
  --output_mode quad \
  --ignore_roi "0,0,160,20" \
  --trt_fp16 \
  --overwrite
```

#### 8.4.3 分屏输出模式 (split)

左右分屏：左原视频 + 右二值化结果

```bash
python infer_videos_trt_progress.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-split-trt" \
  --weights weights/NUDT-SIRST_DNANet-ResNet-18.pth \
  --output_mode split \
  --trt_fp16 \
  --overwrite
```

#### 8.4.4 多模型批量推理

一次运行使用多个模型进行推理：

```bash
python infer_videos_trt_progress.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-multi-model" \
  --weights \
    weights/NUDT-SIRST_DNANet-ResNet-18.pth \
    weights/NUAA-SIRST_DNANet-ResNet-18.pth \
    weights/NUST-SIRST_DNANet-ResNet-18.pth \
  --trt_fp16 \
  --overwrite
```

输出目录结构：
```
result/MY-DATA-multi-model/
├── NUDT-SIRST_DNANet-ResNet-18/
│   └── video1_binary.mp4
├── NUAA-SIRST_DNANet-ResNet-18/
│   └── video1_binary.mp4
└── NUST-SIRST_DNANet-ResNet-18/
    └── video1_binary.mp4
```

### 8.5 如何修改代码以支持你自己的视频推理

如果你想自定义视频推理流程，可以修改 `infer_videos_binary.py` 或创建自己的推理脚本。

#### 8.4.1 修改输入输出目录

找到以下参数进行修改：

```python
# infer_videos_binary.py 中的默认参数
parser.add_argument(
    "--input_dir",
    type=str,
    default="dataset/MY-DATA/红外目标片段",  # 修改这里为你的视频目录
    help="Input video directory.",
)
parser.add_argument(
    "--output_dir",
    type=str,
    default="result/MY-DATA-binary-videos",  # 修改这里为你的输出目录
    help="Output root directory.",
)
```

或者直接在命令行指定：

```bash
python infer_videos_binary.py \
  --input_dir "/path/to/your/videos" \
  --output_dir "/path/to/output" \
  --weights weights/NUDT-SIRST_DNANet-ResNet-18.pth
```

#### 8.4.2 创建自定义推理脚本

如果你需要更灵活的控制，可以创建自己的推理脚本：

```python
# my_infer.py

import cv2
import torch
from pathlib import Path

from model.load_param_data import load_param
from model.model_DNANet import DNANet, Res_CBAM_block
from torchvision import transforms

# 配置
VIDEO_PATH = "path/to/your/video.mp4"
OUTPUT_PATH = "output_video.mp4"
WEIGHT_PATH = "weights/NUDT-SIRST_DNANet-ResNet-18.pth"
DEVICE = "cuda"  # 或 "cpu"
THRESHOLD = 0.0
BASE_SIZE = 256

def load_dnanet(weight_path, device):
    """加载 DNANet 模型"""
    nb_filter, num_blocks = load_param("three", "resnet_18")
    model = DNANet(
        num_classes=1,
        input_channels=3,
        block=Res_CBAM_block,
        num_blocks=num_blocks,
        nb_filter=nb_filter,
        deep_supervision="True",
    )
    ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model = model.to(device).eval()
    return model

def preprocess_frame(frame, size=256):
    """预处理帧"""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, (size, size))
    tensor = torch.from_numpy(frame_resized).permute(2, 0, 1).float() / 255.0

    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tensor = normalize(tensor)
    return tensor.unsqueeze(0)

def infer_video(video_path, output_path, model, device, threshold=0.0, base_size=256):
    """推理视频"""
    cap = cv2.VideoCapture(video_path)

    # 获取视频信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {video_path}")
    print(f"FPS: {fps}, Resolution: {width}x{height}, Frames: {frame_count}")

    # 创建输出视频
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height), isColor=False)

    frame_idx = 0
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # 预处理
            inp = preprocess_frame(frame, base_size).to(device)

            # 推理
            pred = model(inp)

            # 处理输出（深度监督取最后一个）
            if isinstance(pred, (list, tuple)):
                pred = pred[-1]

            # 后处理：二值化
            mask = (pred.squeeze().cpu().numpy() > threshold).astype('uint8') * 255
            mask = cv2.resize(mask, (width, height))

            writer.write(mask)
            frame_idx += 1

            if frame_idx % 100 == 0:
                print(f"Processed {frame_idx}/{frame_count} frames")

    cap.release()
    writer.release()
    print(f"Output saved to: {output_path}")

def main():
    # 设置设备
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 加载模型
    model = load_dnanet(WEIGHT_PATH, device)

    # 推理视频
    infer_video(VIDEO_PATH, OUTPUT_PATH, model, device, THRESHOLD, BASE_SIZE)

if __name__ == "__main__":
    main()
```

#### 8.4.3 支持 TensorRT 的自定义脚本

```python
# my_infer_trt.py

import cv2
import torch
from pathlib import Path
from torch2trt import torch2trt

from model.load_param_data import load_param
from model.model_DNANet import DNANet, Res_CBAM_block
from torchvision import transforms

# 配置
VIDEO_PATH = "path/to/your/video.mp4"
OUTPUT_PATH = "output_video.mp4"
WEIGHT_PATH = "weights/NUDT-SIRST_DNANet-ResNet-18.pth"
DEVICE = "cuda"
THRESHOLD = 0.0
BASE_SIZE = 256
USE_FP16 = True

class DNANetWrapper(torch.nn.Module):
    """包装 DNANet 用于 TensorRT"""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        if isinstance(out, (list, tuple)):
            out = out[-1]
        return out

def load_model(weight_path, device):
    """加载模型"""
    nb_filter, num_blocks = load_param("three", "resnet_18")
    model = DNANet(
        num_classes=1,
        input_channels=3,
        block=Res_CBAM_block,
        num_blocks=num_blocks,
        nb_filter=nb_filter,
        deep_supervision="True",
    )
    ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    return model.to(device).eval()

def convert_to_trt(model, device, input_shape=(1, 3, 256, 256), fp16=True):
    """转换为 TensorRT"""
    wrapper = DNANetWrapper(model).to(device).eval()
    dummy_input = torch.zeros(input_shape, device=device)

    with torch.no_grad():
        trt_model = torch2trt(
            wrapper,
            [dummy_input],
            fp16_mode=fp16,
            max_batch_size=1,
        )

    return trt_model

def preprocess_frame(frame, size=256):
    """预处理帧"""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, (size, size))
    tensor = torch.from_numpy(frame_resized).permute(2, 0, 1).float() / 255.0
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tensor = normalize(tensor)
    return tensor.unsqueeze(0)

def infer_video(video_path, output_path, model, device, threshold=0.0, base_size=256):
    """推理视频"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height), isColor=False)

    frame_idx = 0
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            inp = preprocess_frame(frame, base_size).to(device)
            pred = model(inp)
            mask = (pred.squeeze().cpu().numpy() > threshold).astype('uint8') * 255
            mask = cv2.resize(mask, (width, height))
            writer.write(mask)
            frame_idx += 1

    cap.release()
    writer.release()
    print(f"Output saved to: {output_path}")

def main():
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 加载模型
    model = load_model(WEIGHT_PATH, device)

    # 转换为 TensorRT
    print("Converting to TensorRT...")
    model = convert_to_trt(model, device, fp16=USE_FP16)
    print("TensorRT conversion done!")

    # 推理
    infer_video(VIDEO_PATH, OUTPUT_PATH, model, device, THRESHOLD, BASE_SIZE)

if __name__ == "__main__":
    main()
```

### 8.6 运行推理

```bash
# 处理你自己的视频
python infer_videos_binary.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-binary-videos" \
  --weights weights/NUDT-SIRST_DNANet-ResNet-18.pth \
  --device cuda \
  --backend torch
```

### 8.7 调整二值化阈值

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

### 8.8 选择合适的模型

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

### 8.9 输出结果

推理完成后，结果保存在指定目录：

```
result/MY-DATA-binary-videos/
└── NUDT-SIRST_DNANet-ResNet-18/
    ├── video1_binary.mp4   # 二值化结果 (0/255)
    └── video2_binary.mp4
```

### 8.10 结果视频示例

使用 dev 分支的四分屏模式运行推理：

```bash
python infer_videos_trt_progress.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-quad-trt" \
  --weights \
    weights/NUDT-SIRST_DNANet-ResNet-18.pth \
    weights/NUAA-SIRST_DNANet-ResNet-18.pth \
    weights/NUST-SIRST_DNANet-ResNet-18.pth \
  --output_mode quad \
  --ignore_roi "0,0,160,20" \
  --trt_fp16 \
  --overwrite
```

运行结果示例：

```
[START] device=cuda:0, videos=1, weights=3, mode=quad
[START] ignore_roi=(0, 0, 160, 20)
[MODEL] (1/3) weights/NUDT-SIRST_DNANet-ResNet-18.pth
[MODEL] (2/3) weights/NUAA-SIRST_DNANet-ResNet-18.pth
[MODEL] (3/3) weights/NUST-SIRST_DNANet-ResNet-18.pth
[VIDEO PROGRESS] done=0/1 (0.00%)
[RUN ] (1/1) 红外目标片段.mp4 frames=300
[DONE] 红外目标片段.mp4 frames=300 video_avg_fps=256.42 global_avg_fps=256.42
[VIDEO PROGRESS] done=1/1 (100.00%)

[ALL DONE] elapsed=1.2s global_avg_fps=256.42
```

输出文件：
```
result/MY-DATA-quad-trt/
└── 红外目标片段_quad.mp4   # 四分屏视频 (原视频 + 3个模型检测结果)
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

## 10. dev 分支代码改动说明

本项目 dev 分支在官方代码基础上进行了以下扩展和改进：

### 10.1 新增文件

| 文件 | 说明 |
|------|------|
| `infer_videos_binary.py` | PyTorch/CUDA 视频推理脚本，支持多模型批量推理 |
| `infer_videos_trt_progress.py` | TensorRT 推理脚本，支持四分屏、分屏、ROI屏蔽等高级功能 |
| `TRT_VIDEO_INFERENCE_USAGE.md` | TensorRT 推理使用说明 |

### 10.2 核心代码改动

#### 模型包装器 (DNANetInferWrapper)

处理深度监督输出，自动取最后一个输出：

```python
class DNANetInferWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if isinstance(out, (list, tuple)):
            out = out[-1]  # 取深度监督的最后一个输出
        return out
```

#### TensorRT 引擎缓存

首次推理自动构建引擎并缓存，后续运行自动加载：

```python
# 缓存目录: weights/trt_engines/
# 文件命名: {model_tag}_bs1_{base_size}_fp16{int(fp16)}.pth
```

#### ROI 区域屏蔽

支持在推理时屏蔽指定区域（如字幕、UI）：

```python
def parse_roi(roi_text: str):
    # 格式: x1,y1,x2,y2
    # 示例: "0,0,160,20" 屏蔽左上角 160x20 区域
    parts = [int(p.strip()) for p in roi_text.split(",")]
    return (parts[0], parts[1], parts[2], parts[3])
```

#### 四分屏输出

使用 OpenCV 拼接四个画面：

```python
# 左上: 原始视频 | 右上: 模型1检测结果
# 左下: 模型2检测结果 | 右下: 模型3检测结果
top = cv2.hconcat([frame, model_masks[0]])
bottom = cv2.hconcat([model_masks[1], model_masks[2]])
quad = cv2.vconcat([top, bottom])
```

### 10.3 命令行参数对比

| 参数 | infer_videos_binary.py | infer_videos_trt_progress.py |
|------|------------------------|----------------------------|
| `--input_dir` | ✅ | ✅ |
| `--output_dir` | ✅ | ✅ |
| `--weights` | ✅ (多模型) | ✅ (多模型) |
| `--device` | ✅ | - (固定 CUDA) |
| `--backend` | ✅ (torch/trt) | - (固定 TRT) |
| `--trt_fp16` | ✅ | ✅ |
| `--output_mode` | - | ✅ (mask/split/quad) |
| `--ignore_roi` | - | ✅ |
| `--overwrite` | ✅ | ✅ |
| `--limit` | ✅ | ✅ |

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
