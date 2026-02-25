# TensorRT 视频推理使用说明

本文档说明如何使用 `infer_videos_trt_progress.py` 对目录中的红外视频进行 TensorRT 推理，并生成二值化结果视频。

## 1. 功能说明

脚本路径：

- `infer_videos_trt_progress.py`

支持能力：

- 使用 TensorRT（`torch2trt`）进行 CUDA 推理
- 输入视频目录，输出二值化视频（像素值 0/255）
- 可选左右分屏输出（左原视频，右二值化视频）
- 可选四分屏输出（左上原视频，右上/左下/右下为 3 个模型的二值化结果）
- 四分屏模式下在每个二值化子画面的右上角标注模型名
- 实时打印进度（所有视频处理进度）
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
- `--ignore_roi`：屏蔽检测 ROI，格式 `x1,y1,x2,y2`  
  例如：`0,0,160,20`（可用于屏蔽字幕区域）  
  默认：空（不屏蔽）
- `--output_mode`：输出模式  
  可选：`mask`（仅二值化视频）/ `split`（左右分屏：左原视频，右二值化视频）/ `quad`（四分屏：左上原视频，其余 3 屏分别为 3 个模型二值化结果）  
  默认：`mask`
- `--engine_cache_dir`：TensorRT 引擎缓存目录  
  默认：`weights/trt_engines`
- `--trt_fp16`：开启 FP16 引擎构建（推荐）
- `--overwrite`：覆盖已存在输出视频
- `--limit`：仅处理前 N 个视频，`0` 为处理全部  
  默认：`0`
- `--print_every`：兼容保留参数（当前默认不打印单视频帧级进度）  
  默认：`0`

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
  --trt_fp16
```

### 4.3 生成左右分屏视频（左原视频，右二值化）

```bash
python infer_videos_trt_progress.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-binary-videos-trt-split" \
  --weights weights/NUDT-SIRST_DNANet-ResNet-18.pth \
  --trt_fp16 \
  --output_mode split \
  --overwrite
```

### 4.4 屏蔽字幕 ROI 后再推理

假设原始视频右上角字幕区域为 `(0,0)~(160,20)`，可用：

```bash
python infer_videos_trt_progress.py \
  --input_dir "dataset/MY-DATA/红外目标片段" \
  --output_dir "result/MY-DATA-binary-videos-trt-split" \
  --weights weights/NUDT-SIRST_DNANet-ResNet-18.pth \
  --trt_fp16 \
  --output_mode split \
  --ignore_roi "0,0,160,20" \
  --overwrite
```

说明：

- ROI 屏蔽逻辑是在二值化结果上将该区域强制置 0。
- 如果坐标超出视频边界，程序会自动裁剪到有效范围。

### 4.5 3 个模型同视频四分屏输出（推荐用于对比）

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

说明：

- `quad` 模式要求至少 3 个权重；若超过 3 个，仅使用前 3 个。
- 输出为单个四分屏视频，文件名形如 `xxx_quad.mp4`。
- 四分屏布局固定为：
  - 左上：原始视频
  - 右上：模型1二值化结果
  - 左下：模型2二值化结果
  - 右下：模型3二值化结果
- 每个二值化子画面右上角会显示对应模型名。

## 5. 输出目录结构

`mask/split` 模式下，输出目录按模型名分子目录，例如：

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

`quad` 模式下，不再按模型分子目录拆分，而是直接输出到 `--output_dir`，例如：

```text
result/MY-DATA-quad-trt/
  xxx_quad.mp4
  yyy_quad.mp4
```

## 6. 日志解读

- `[START]`：任务总览（视频数、模型数、总任务数）
- `[MODEL]`：当前加载的权重
- `[VIDEO PROGRESS]`：所有视频已完成数量与百分比
- `[RUN ]`：开始处理某个视频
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
