from src.video_transcriber.audio_extractor import extract_audio
from src.video_transcriber.transcription import transcribe_whisper_for_meeeting as transcribe_whisper
from src.summarize.generate_summarize import (
    generate_zh_summary,
    initialize_summarizer,
    read_txt_file
)
import torch
import gradio as gr
import tempfile
import os

# 预加载模型（服务启动时执行）
device = "cuda" if torch.cuda.is_available() else "cpu"

# 初始化摘要模型（全局只加载一次）
summarizer_tokenizer, summarizer_model, eos_token_id = initialize_summarizer("models/deepseek-r1-distill-qwen-1.5b")

def process_video(video_path):
    """视频处理流水线"""
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            # 步骤1：提取音频,如果文件出现则进行下一步

            audio_path = os.path.join(tmpdir, "audio.wav")
            extract_audio(video_path, audio_path)

            # 步骤2：语音转写
            transcription_path = os.path.join(tmpdir, "transcription.txt")
            transcribe_whisper(
                MODEL_DIR="models/faster-whisper-medium",
                AUDIO_FILE=audio_path,
                OUTPUT_FILE=transcription_path
            )

            # 步骤3：读取转写结果
            input_text = read_txt_file(transcription_path)

            # 步骤4：生成摘要
            summary = generate_zh_summary(
                summarizer_model,
                summarizer_tokenizer,
                input_text,
                eos_token_id
            )

            return summary

    except Exception as e:
        return f"处理失败：{str(e)}"

if __name__ == "__main__":
    # 创建Gradio界面（修正Video参数）
    demo = gr.Interface(
        fn=process_video,
        inputs=gr.Video(
            label="上传视频文件",
            sources=["upload"],
            format="mp4"         # 保留格式指示
        ),
        outputs=gr.Markdown(
            label="摘要结果",
        ),
        title="智能视频摘要系统",
        description="上传MP4视频文件，自动生成文字摘要（支持长视频处理）",
        allow_flagging="never"
    )

    # 启动服务（设置30分钟超时）
    demo.launch(
        server_name="0.0.0.0",
        server_port=7861,
        show_error=True,
    )