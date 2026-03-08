# 短视频摘要生成

## 项目介绍

VideoSummarize 是一个基于深度学习的视频摘要生成系统，能够自动分析视频内容，提取关键帧和音频信息，生成结构化的视频摘要。该系统结合了多种预训练模型，实现了从视频到文本摘要的端到端处理流程。

## 项目结构

```
VideoSummarize/
├── appdemo/             # 应用示例文件
├── demo/                # 演示 notebooks
├── models/              # 预训练模型
│   ├── deepseek-r1-distill-qwen-1.5b/  # 文本生成模型
│   ├── faster-whisper-medium/          # 音频转录模型
│   └── vit-base-patch16-224/           # 视觉特征提取模型
├── src/                 # 核心功能模块
│   ├── summarize/       # 摘要生成模块
│   ├── video_processor/ # 视频处理模块
│   └── video_transcriber/ # 音频转录模块
├── video/               # 视频和处理结果
├── README.md            # 项目说明
└── requirements.txt     # 依赖库
```

## 安装步骤

### 1. 环境要求

- Python 3.9.21
- CUDA 11.8+ (推荐使用GPU加速)
- 足够的磁盘空间用于存储模型和视频文件

我的设备：GTX1660ti laptop 6GB

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 下载预训练模型

项目使用以下预训练模型：

- faster-whisper-medium: 用于音频转录
- vit-base-patch16-224: 用于关键帧提取
- deepseek-r1-distill-qwen-1.5b: 用于文本生成

模型文件应放置在 `models/` 目录下。

使用 `modelsdownload.ipynb`下载模型。

最后运行app5.py

## 依赖库

| 类别         | 技术/库        | 版本        | 用途         |
| ------------ | -------------- | ----------- | ------------ |
| 深度学习框架 | PyTorch        | 2.6.0+cu118 | 模型推理     |
| 自然语言处理 | Transformers   | 4.49.0      | 模型加载     |
| 音频处理     | Faster Whisper | 1.1.1       | 音频转录     |
| 音频处理     | Librosa        | 0.11.0      | 音频分析     |
| 视频处理     | MoviePy        | 2.1.2       | 视频操作     |
| 视频处理     | OpenCV         | 4.11.0.86   | 图像处理     |
| 视频处理     | Decord         | 0.6.0       | 视频解码     |
| 界面         | Gradio         | 4.44.1      | 构建用户界面 |
| 工具库       | tqdm           | 4.67.1      | 进度显示     |

## 使用方法

### 1. 准备视频文件

将待处理的视频文件放置在 `video/` 目录下，命名为 `input.mp4`。

### 2. 学习过程

主要位于demo目录下。

### 3. 查看结果

处理完成后，结果文件会保存在以下位置：

- 摘要文件: `video_summary.txt`
- 转录文件: `video/transcriptions.json`
- 关键帧文件: `video/input_kf_features.pt`
- 带标签文件: `video/output_data_with_labels.pt`
- 描述文件: `video/descriptions_chunk*.json`

### ４.结果

![Result](./assets/Result.png)

## 核心功能模块

### 1. 音频转录模块 (`src/video_transcriber/`)

- **transcription.py**：使用 Faster Whisper 模型将视频音频转录为文本，支持进度显示和JSON格式输出
- **audio_extractor.py**：从视频中提取音频
- **align_audio.py**：将转录的音频与关键帧对齐

### 2. 视频处理模块 (`src/video_processor/`)

- **KeyframeExtractor.py**：使用 ViT 模型提取视频关键帧，基于特征方差计算帧重要性，支持批量处理和缓存机制
- **LabelGenerator.py**：使用 MobileNetV3 为关键帧生成视觉标签，支持批量处理

### 3. 摘要生成模块 (`src/summarize/`)

- **generate_summarize.py**：生成视频摘要
- **generate_video.py**：生成摘要视频

## 工作流程

1. **提取音频**：从视频文件中提取音频
2. **提取关键帧**：使用 ViT 模型分析视频帧，基于特征方差计算帧重要性，提取关键帧
3. **转录音频**：使用 Faster Whisper 模型将音频转录为文本
4. **生成视觉标签**：使用 MobileNetV3 为关键帧生成视觉标签
5. **对齐音频与关键帧**：将转录的文本与关键帧时间对齐
6. **生成描述**：基于关键帧和对应音频生成描述
7. **生成摘要**：基于描述生成视频摘要

## 性能优化

1. **批量处理**：关键帧提取和标签生成支持批量处理，提高GPU利用率
2. **缓存机制**：关键帧提取结果会被缓存，避免重复计算
3. **进度显示**：各模块都有详细的进度显示，提升用户体验
4. **GPU加速**：所有模型推理都使用GPU加速

## 运行时长记录

- 音频转录：5分20秒 (3G视频)
- ViT关键帧提取：8分钟 (1G视频)
- MobileNetV3标签生成：7分52秒 (优化后)
- 音频与关键帧对齐：7分52秒
- 摘要生成：7分48秒

## 常见问题与解决方案

### CUDA相关错误

如果出现以下错误且已安装Cuda11.X的版本，只需要将安装目录下的bin中的cublas64_11.dll复制一份并修改为cublas64_12.dll：

```python
RuntimeError: Library cublas64_12.dll is not found or cannot be loaded
```
