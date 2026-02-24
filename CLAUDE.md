# CLAUDE.md

本文件为 Claude Code (claude.ai/code) 在本项目中工作时提供指导。

## 项目概述

这是**密集嵌套注意力网络（DNANet）**的红外小目标检测（SIRST）实现。项目包含训练、测试和推理流程，用于检测图像中的红外小目标。

发表于 IEEE Transactions on Image Processing。

## 命令

### 训练
```bash
python train.py --base_size 256 --crop_size 256 --epochs 1500 --dataset [dataset-name] --split_method 50_50 --model DNANet --backbone resnet_18 --deep_supervision True --train_batch_size 16 --test_batch_size 16 --mode TXT
```

### 测试
```bash
python test.py --base_size 256 --crop_size 256 --st_model [trained_model] --model_dir [model_dir] --dataset [dataset-name] --split_method 50_50 --model DNANet --backbone resnet_18 --deep_supervision True --test_batch_size 1 --mode TXT
```

### 可视化
```bash
python visulization.py --base_size 256 --crop_size 256 --st_model [trained_model] --model_dir [model_dir] --dataset [dataset-name] --split_method 50_50 --model DNANet --backbone resnet_18 --deep_supervision True --test_batch_size 1 --mode TXT
```

### Demo（单图推理）
```bash
python demo.py --base_size 256 --crop_size 256 --img_demo_dir [img_dir] --img_demo_index [image_name] --model DNANet --backbone resnet_18 --deep_supervision True --test_batch_size 1 --mode TXT --suffix [img_suffix]
```

## 架构

### 模型 (`model/model_DNANet.py`)
- **DNANet**: 密集嵌套注意力网络，包含嵌套密集连接和注意力机制
- **Res_CBAM_block**: 残差 CBAM（通道 + 空间注意力）模块
- **ChannelAttention** / **SpatialAttention**: 用于特征细化的注意力模块
- 支持 VGG 和 ResNet 骨干网络（vgg_10, resnet_10, resnet_18, resnet_34）
- 支持深度监督以实现多尺度预测

### 训练 (`train.py`)
- SoftIoU 损失函数
- Adam 或 Adagrad 优化器
- CosineAnnealingLR 学习率调度器
- 按 mIoU 最佳模型保存到 `result/` 目录

### 评估指标 (`model/metric.py`)
- **ROCMetric**: ROC 曲线计算（不同阈值下的召回率/精确率）
- **PD_FA**: 检测概率与虚警率
- **mIoU**: 平均交并比

### 数据加载 (`model/utils.py`, `model/load_param_data.py`)
- `TrainSetLoader`: 训练数据集，包含数据增强（翻转、随机裁剪、缩放、高斯模糊）
- `TestSetLoader`: 测试数据集，固定 256x256 分辨率
- `DemoLoader`: 单图推理
- 支持数据集：NUDT-SIRST, NUAA-SIRST, NUST-SIRST

## 关键参数

| 参数 | 描述 | 默认值 |
|-----------|-------------|---------|
| `--dataset` | 数据集名称 | NUDT-SIRST |
| `--backbone` | 骨干网络 | resnet_18 |
| `--deep_supervision` | 启用深度监督 | True |
| `--base_size` | 输入图像尺寸 | 256 |
| `--epochs` | 训练轮数 | 1500 |
| `--lr` | 学习率 | 0.05 |

## 目录结构

```
/dataset/
  /NUAA-SIRST/   - images/, masks/, 50_50/train.txt, test.txt
  /NUDT-SIRST/   - images/, masks/, 50_50/train.txt, test.txt
  /NUST-SIRST/   - images/, masks/, 10000_100/train.txt, test.txt
/model/
  model_DNANet.py  - 网络架构
  utils.py          - 数据加载器、工具函数
  metric.py         - 评估指标
  loss.py           - SoftIoU 损失
  load_param_data.py - 数据集/参数加载
  parse_args_*.py  - CLI 参数解析
/weights/           - 预训练模型权重
/result/            - 训练输出、最佳模型
/train.py           - 训练脚本
/test.py            - 测试脚本
/visulization.py    - 结果可视化
/demo.py            - 单图演示
```

## 依赖

- Python 3.6+
- PyTorch 1.7+
- torchvision 0.8.1+
- CUDA 11.1+
- scikit-image（用于 PD_FA 指标中的连通分量分析）
- tqdm, matplotlib, scipy, numpy, PIL
