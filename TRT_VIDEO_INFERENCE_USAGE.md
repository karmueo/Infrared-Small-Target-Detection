# TensorRT 视频推理使用说明

本文档说明如何使用 `infer_videos_trt_progress.py` 对目录中的红外视频进行 TensorRT 推理，并生成二值化结果视频。

## 1. 功能说明

脚本路径：

- `infer_videos_trt_progress.py`

支持能力：

- 使用 TensorRT（`torch2trt`）进行 CUDA 推理
- 输入视频目录，输出二值化视频（像素值 0/255）
- 实时打印进度（任务进度 + 帧进度）
- 打印单视频平均 FPS 与全局平均 FPS
- 支持 TensorRT 引擎缓存复用（避免重复构建）

## 2. 前置条件

- 已安装并可用 CUDA（`torch.cuda.is_available()` 为 `True`）
- 已安装并可用 TensorRT Python 绑定（`import tensorrt` 成功）
- 已安装 `torch2trt`
- 权重文件已存在，例如：
  - `weights/NUDT-SIRST_DNANet-ResNet-18.pth`
  - `weights/NUAA-SIRST_DNANet-ResNet-18.pth`
  - `weights/NUST-SIRST_DNANet-ResNet-18.pth`

## 3. 参数说明

- `--input_dir`：输入视频目录  
  默认：`dataset/MY-DATA/红外目标片段`
- `--output_dir`：输出根目录  
  默认：`result/MY-DATA-binary-videos-trt`
- `--weights`：权重路径列表（空格分隔多个）
- `--base_size`：模型输入尺寸  
  默认：`256`
- `--threshold`：二值化阈值，规则为 `pred > threshold`  
  默认：`0.0`
- `--engine_cache_dir`：TensorRT 引擎缓存目录  
  默认：`weights/trt_engines`
- `--trt_fp16`：开启 FP16 引擎构建（推荐）
- `--overwrite`：覆盖已存在输出视频
- `--limit`：仅处理前 N 个视频，`0` 为处理全部  
  默认：`0`
- `--print_every`：每 N 帧打印一次帧级进度和实时 FPS  
  默认：`25`

## 4. 常用命令

### 4.1 先跑 1 个视频（建议先验证）

```bash
python infer_videos_trt_progress.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-binary-videos-trt" \
  --weights weights/NUDT-SIRST_DNANet-ResNet-18.pth \
  --trt_fp16 \
  --limit 1 \
  --overwrite
```

### 4.2 全量跑 3 个模型

```bash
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

## 5. 输出目录结构

输出目录按模型名分子目录，例如：

```text
result/MY-DATA-binary-videos-trt/
  NUDT-SIRST_DNANet-ResNet-18/
    xxx_binary.mp4
  NUAA-SIRST_DNANet-ResNet-18/
    xxx_binary.mp4
  NUST-SIRST_DNANet-ResNet-18/
    xxx_binary.mp4
```

TensorRT 引擎缓存默认在：

- `weights/trt_engines/`

## 6. 日志解读

- `[START]`：任务总览（视频数、模型数、总任务数）
- `[MODEL]`：当前加载的权重
- `[RUN ]`：开始处理某个视频
- `frame=... cur_fps=...`：当前视频帧级进度和实时 FPS
- `[DONE] ... video_avg_fps=... global_avg_fps=...`：单视频完成，输出该视频平均 FPS 和全局平均 FPS
- `[ALL DONE]`：全部结束

## 7. 常见问题

### 7.1 报错：`CUDA 不可用，无法使用 TensorRT`

说明当前 Python 环境无法访问 GPU。请先检查：

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### 7.2 报错：TensorRT Builder 初始化失败

通常是 TensorRT/CUDA 运行时版本或库路径不一致。可先做最小验证：

```bash
python - <<'PY'
import tensorrt as trt
b = trt.Builder(trt.Logger(trt.Logger.WARNING))
print("builder_ok", b is not None)
PY
```

### 7.3 引擎缓存与当前环境不兼容

删除缓存后重建：

```bash
rm -rf weights/trt_engines/*
```

风险提示：该操作会删除已构建引擎，后续首次推理会重新编译，耗时较长。  
回滚方案：先备份目录再删除，例如：

```bash
mv weights/trt_engines weights/trt_engines_backup_$(date +%Y%m%d_%H%M%S)
mkdir -p weights/trt_engines
```
