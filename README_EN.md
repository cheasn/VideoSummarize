# VideoSummarize Project

## Project Introduction

VideoSummarize is a deep learning-based video summarization system that can automatically analyze video content, extract keyframes and audio information, and generate structured video summaries. The system combines multiple pre-trained models to achieve an end-to-end processing pipeline from video to text summary.

## Project Structure

```
VideoSummarize/
├── appdemo/             # Application example files
├── demo/                # Demo notebooks
├── models/              # Pre-trained models
│   ├── deepseek-r1-distill-qwen-1.5b/  # Text generation model
│   ├── faster-whisper-medium/          # Audio transcription model
│   └── vit-base-patch16-224/           # Visual feature extraction model
├── src/                 # Core functional modules
│   ├── summarize/       # Summarization generation module
│   ├── video_processor/ # Video processing module
│   └── video_transcriber/ # Audio transcription module
├── video/               # Videos and processing results
├── README.md            # Project documentation (Chinese)
├── README_EN.md         # Project documentation (English)
└── requirements.txt     # Dependencies
```

## Installation Steps

### 1. Environment Requirements

- Python 3.9.21
- CUDA 11.8 (GPU acceleration recommended)
- Sufficient disk space for storing models and video files

my pc：GTX1660ti laptop 6GB

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download Pre-trained Models

The project uses the following pre-trained models:

- faster-whisper-medium: For audio transcription
- vit-base-patch16-224: For keyframe extraction
- deepseek-r1-distill-qwen-1.5b: For text generation

Model files should be placed in the `models/` directory.

Use `modelsdownload.ipynb` to download models.

Then run app5.py.

## Dependencies

| Category                    | Technology/Library | Version     | Purpose                 |
| --------------------------- | ------------------ | ----------- | ----------------------- |
| Deep Learning Framework     | PyTorch            | 2.6.0+cu118 | Model inference         |
| Natural Language Processing | Transformers       | 4.49.0      | Model loading           |
| Audio Processing            | Faster Whisper     | 1.1.1       | Audio transcription     |
| Audio Processing            | Librosa            | 0.11.0      | Audio analysis          |
| Video Processing            | MoviePy            | 2.1.2       | Video operations        |
| Video Processing            | OpenCV             | 4.11.0.86   | Image processing        |
| Video Processing            | Decord             | 0.6.0       | Video decoding          |
| Interface                   | Gradio             | 4.44.1      | Building user interface |
| Utilities                   | tqdm               | 4.67.1      | Progress display        |

## Usage

### 1. Prepare Video File

Place the video file to be processed in the `video/` directory and name it `input.mp4`.

### 2. View Results

After processing is complete, result files will be saved in the following locations:

- Summary file: `video_summary.txt`
- Transcription file: `video/transcriptions.json`
- Keyframe file: `video/input_kf_features.pt`
- Labeled file: `video/output_data_with_labels.pt`
- Description files: `video/descriptions_chunk*.json`

### 3.result


![1772976116429](image/README_EN/1772976116429.png)

## Core Functional Modules

### 1. Audio Transcription Module (`src/video_transcriber/`)

- **transcription.py**: Uses Faster Whisper model to transcribe video audio to text, supports progress display and JSON format output
- **audio_extractor.py**: Extracts audio from video
- **align_audio.py**: Aligns transcribed audio with keyframes

### 2. Video Processing Module (`src/video_processor/`)

- **KeyframeExtractor.py**: Uses ViT model to extract video keyframes, calculates frame importance based on feature variance, supports batch processing and caching mechanism
- **LabelGenerator.py**: Uses MobileNetV3 to generate visual labels for keyframes, supports batch processing

### 3. Summarization Generation Module (`src/summarize/`)

- **generate_summarize.py**: Generates video summaries
- **generate_video.py**: Generates summary videos

## Workflow

1. **Extract Audio**: Extract audio from video file
2. **Extract Keyframes**: Use ViT model to analyze video frames, calculate frame importance based on feature variance, extract keyframes
3. **Transcribe Audio**: Use Faster Whisper model to transcribe audio to text
4. **Generate Visual Labels**: Use MobileNetV3 to generate visual labels for keyframes
5. **Align Audio with Keyframes**: Align transcribed text with keyframe timestamps
6. **Generate Descriptions**: Generate descriptions based on keyframes and corresponding audio
7. **Generate Summary**: Generate video summary based on descriptions

## Performance Optimization

1. **Batch Processing**: Keyframe extraction and label generation support batch processing to improve GPU utilization
2. **Caching Mechanism**: Keyframe extraction results are cached to avoid repeated calculations
3. **Progress Display**: Each module has detailed progress display to enhance user experience
4. **GPU Acceleration**: All model inference uses GPU acceleration

## Runtime Records

- Audio Transcription: 5 minutes 20 seconds (3GB video)
- ViT Keyframe Extraction: 8 minutes (1GB video)
- MobileNetV3 Label Generation: 7 minutes 52 seconds (optimized)
- Audio to Keyframe Alignment: 7 minutes 52 seconds
- Summary Generation: 7 minutes 48 seconds

## Common Issues and Solutions

### CUDA Related Errors

If you encounter the following error and have CUDA 11.X installed, simply copy cublas64_11.dll from the bin directory of the installation directory and rename it to cublas64_12.dll:

```python
RuntimeError: Library cublas64_12.dll is not found or cannot be loaded
```

### Out of Memory

- Reduce batch processing size
- Process smaller video files
- Clear GPU cache
